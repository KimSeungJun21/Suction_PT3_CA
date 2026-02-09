import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def MSE(y, y_, reduce=True):
    # 첫 번째 차원(배치)을 제외한 나머지 차원들에 대해 평균
    mse = torch.mean((y - y_)**2, dim=list(range(1, len(y.shape))))
    return torch.mean(mse) if reduce else mse

def RMSE(y, y_):
    return torch.sqrt(torch.mean((y - y_)**2))

def Gaussian_NLL(y, mu, sigma, reduce=True):
    # log(sigma) + 0.5*log(2*pi) + 0.5*((y-mu)/sigma)**2
    logprob = -torch.log(sigma) - 0.5 * np.log(2 * np.pi) - 0.5 * ((y - mu) / sigma)**2
    loss = torch.mean(-logprob, dim=list(range(1, len(y.shape))))
    return torch.mean(loss) if reduce else loss

def Gaussian_NLL_logvar(y, mu, logvar, reduce=True):
    # logvar를 사용하여 수치적 안정성을 높인 NLL
    log_likelihood = 0.5 * (
        -torch.exp(-logvar) * (mu - y)**2 - np.log(2 * np.pi) - logvar
    )
    loss = torch.mean(-log_likelihood, dim=list(range(1, len(y.shape))))
    return torch.mean(loss) if reduce else loss

def NIG_NLL(y, gamma, v, alpha, beta, reduce=True, eps=1e-8):
    """
    Normal-Inverse-Gamma Negative Log-Likelihood
    
    수치적 안정성을 위해 eps를 추가하여:
    - twoBlambda가 0에 가까워질 때 torch.log에서 -inf 발생 방지
    - v가 0에 가까워질 때 분모가 0이 되는 문제 방지
    """
    twoBlambda = 2 * beta * (1 + v) + eps  # eps 추가로 안전성 확보

    # v에도 eps 추가하여 수치적 안정성 확보
    nll = (0.5 * torch.log(np.pi / (v + eps))
           - alpha * torch.log(twoBlambda)
           + (alpha + 0.5) * torch.log(v * (y - gamma)**2 + twoBlambda)
           + torch.lgamma(alpha)
           - torch.lgamma(alpha + 0.5))

    return torch.mean(nll) if reduce else nll

def KL_NIG(mu1, v1, a1, b1, mu2, v2, a2, b2):
    # 두 Normal-Gamma 분포 사이의 KL Divergence
    KL = 0.5 * (a1 - 1) / b1 * (v2 * (mu2 - mu1)**2) \
        + 0.5 * v2 / v1 \
        - 0.5 * torch.log(torch.abs(v2) / torch.abs(v1)) \
        - 0.5 + a2 * torch.log(b1 / b2) \
        - (torch.lgamma(a1) - torch.lgamma(a2)) \
        + (a1 - a2) * torch.digamma(a1) \
        - (b1 - b2) * a1 / b1
    return KL

def NIG_Reg(y, gamma, v, alpha, beta, omega=0.01, reduce=True, kl=False):
    error = torch.abs(y - gamma)

    if kl:
        # 특정 타겟 분포와의 KL를 규제항으로 사용
        kl_val = KL_NIG(gamma, v, alpha, beta, gamma, torch.tensor(omega).to(y.device), 1 + omega, beta)
        reg = error * kl_val
    else:
        # Evidence 기반의 규제항
        evi = 2 * v + alpha
        reg = error * evi

    return torch.mean(reg) if reduce else reg

# def EvidentialRegressionLoss(y_true, evidential_output, coeff=1.0):
#     # 이전에 만든 DenseNormalGamma 레이어의 출력을 4개로 쪼개기
#     units = evidential_output.shape[-1] // 4
#     gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
#     if y_true.dim() == evidential_output.dim() - 1:
#         y_true = y_true.unsqueeze(-1)

#     loss_nll = NIG_NLL(y_true, gamma, v, alpha, beta)
#     loss_reg = NIG_Reg(y_true, gamma, v, alpha, beta)
    
#     return loss_nll + coeff * loss_reg


def get_thresholds(v, alpha, beta, eps=1e-8):
    """
    MT-ENet 논문의 임계값 계산 함수
    NLL 손실이 불확실성을 증가시키기 시작하는 지점을 의미하는 임계값들을 계산합니다.
    
    Args:
        v: Precision parameter (torch.Tensor)
        alpha: Shape parameter (torch.Tensor)
        beta: Rate parameter (torch.Tensor)
        eps: Small value for numerical stability (float, default=1e-8)
    
    Returns:
        u_nu: Threshold based on nu parameter
        u_alpha: Threshold based on alpha parameter
    """
    # U_nu 계산 [cite: 172, 485]
    # 수치적 안정성을 위해 eps 추가 (v나 alpha가 0에 가까울 때 ZeroDivisionError 방지)
    u_nu = (beta * (v + 1)) / (alpha * v + eps)
    
    # U_alpha 계산 (torch.digamma 사용) [cite: 172, 481]
    # exp(psi(alpha + 0.5) - psi(alpha)) - 1
    u_alpha = (2 * beta * (1 + v) / (v + eps)) * (torch.exp(torch.digamma(alpha + 0.5) - torch.digamma(alpha)) - 1)
    
    return u_nu, u_alpha


def Lipschitz_MSE(y, gamma, v, alpha, beta, reduce=True, eps=1e-8):
    """
    MT-ENet 논문의 Lipschitz Modified MSE Loss ($L_{mse}^*$)
    
    에러의 제곱이 특정 임계값보다 작을 때는 일반 MSE처럼 동작하고,
    클 때는 그래디언트 크기가 제한되는 선형 함수로 동작합니다.
    
    Args:
        y: Ground truth values (torch.Tensor)
        gamma: Predicted mean values (torch.Tensor)
        v: Precision parameter (torch.Tensor)
        alpha: Shape parameter (torch.Tensor)
        beta: Rate parameter (torch.Tensor)
        reduce: Whether to reduce to scalar (bool)
        eps: Small value for numerical stability in sqrt (float, default=1e-8)
    
    Returns:
        Lipschitz modified MSE loss
    """
    # v, alpha, beta는 그래디언트 전파 방지 (불확실성 파라미터가 정확도 최적화에 오염되지 않도록)
    v_det = v.detach()
    alpha_det = alpha.detach()
    beta_det = beta.detach()
    
    u_nu, u_alpha = get_thresholds(v_det, alpha_det, beta_det, eps=eps)
    u_va = torch.min(u_nu, u_alpha)  # U_{nu,alpha} = min(U_nu, U_alpha)
    
    error_sq = (y - gamma)**2
    abs_error = torch.abs(y - gamma)
    
    # 임계값에 따른 조건부 손실 계산
    # error_sq < u_va: 일반 MSE
    # error_sq >= u_va: 선형 함수 (2 * sqrt(u_va) * |error| - u_va)
    # 수치적 안정성을 위해 sqrt 안에 eps 추가
    loss = torch.where(
        error_sq < u_va,
        error_sq,
        2 * torch.sqrt(u_va + eps) * abs_error - u_va
    )
    
    return torch.mean(loss) if reduce else loss

def EvidentialRegressionLoss(y_true, evidential_output, coeff=1.0, 
                             high_score_weight=10.0, high_score_threshold=0.8):
    """
    Evidential Regression Loss with High-Score Weighting
    
    논리적 근거:
    - 고득점(0.8+) 데이터는 전체의 1% 미만으로 매우 희귀함
    - 이들을 제대로 학습시키기 위해 가중치를 높여야 함
    - 고득점 지점에 대한 정확한 예측은 성능 향상에 핵심적
    
    Args:
        y_true: Ground truth scores (B, N) or (B, N, 1)
        evidential_output: Model output [gamma, v, alpha, beta] (B, N, 4)
        coeff: Evidence regularizer coefficient
        high_score_weight: 가중치 for high-score points (>= threshold)
        high_score_threshold: 고득점 기준 (기본 0.8)
    
    Returns:
        Weighted evidence loss
    """
    # 이전에 만든 DenseNormalGamma 레이어의 출력을 4개로 쪼개기
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    if y_true.dim() == evidential_output.dim() - 1:
        y_true = y_true.unsqueeze(-1)

    # 기본 Loss 계산 (reduce=False로 각 점별 Loss 유지)
    loss_nll = NIG_NLL(y_true, gamma, v, alpha, beta, reduce=False)
    loss_reg = NIG_Reg(y_true, gamma, v, alpha, beta, reduce=False, kl=False)
    
    # ✅ 고득점 가중치 적용
    # label_score가 threshold 이상인 지점에 대해 강한 가중치 부여
    # 고득점 데이터를 더 중요하게 학습시킴
    y_true_squeezed = y_true.squeeze(-1) if y_true.dim() > 1 else y_true
    score_weights = torch.where(
        y_true_squeezed >= high_score_threshold,
        torch.tensor(high_score_weight, device=y_true.device, dtype=y_true.dtype),
        torch.tensor(1.0, device=y_true.device, dtype=y_true.dtype)
    )
    
    # 차원 맞추기
    if loss_nll.dim() > score_weights.dim():
        score_weights = score_weights.unsqueeze(-1)
    elif loss_nll.dim() < score_weights.dim():
        score_weights = score_weights.squeeze(-1)
    
    # 가중치 적용
    weighted_loss_nll = (loss_nll * score_weights).mean()
    weighted_loss_reg = (loss_reg * score_weights).mean()
    
    return weighted_loss_nll + coeff * weighted_loss_reg


def CollisionAware_EvidentialLoss(y_true, evidential_output, collision_mask, 
                                   coeff=1e-2, collision_weight=0.3, eps=1e-8):
    """
    Collision 정보를 고려한 Evidential Loss
    
    논리적 근거:
    1. 정상 지점(normal_mask): 원본 점수(label_score)에 대해 Evidence Loss 적용
       - 모델이 정확한 점수와 불확실성을 학습하도록 함
    2. 충돌 지점(collision_mask): 점수 0을 타겟으로 Evidence Loss 적용
       - 충돌 지점은 점수가 0이어야 하므로, 모델이 이를 학습하도록 함
       - 하지만 collision_weight로 가중치를 줄여 Evidence 학습에 방해되지 않도록 함
    3. 가중치 조절: collision_weight (기본 0.3)로 충돌 loss의 영향력을 제한
       - 너무 강하면 Evidence 학습이 방해받고, 너무 약하면 Collision을 무시함
    
    Args:
        y_true: Ground truth score (B, N) - 원본 점수 (collision 반영 전)
        evidential_output: [gamma, v, alpha, beta] (B, N, 4)
        collision_mask: Collision 정보 (B, N) - 1이면 충돌, 0이면 정상
        coeff: Evidence regularizer 계수 (기본 1e-2)
        collision_weight: Collision loss의 가중치 (기본 0.3 - 너무 강하지 않게)
        eps: 수치 안정성을 위한 작은 값
    
    Returns:
        Total loss combining normal evidence loss and collision-aware loss
    """
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    # 차원 맞추기
    if y_true.dim() == evidential_output.dim() - 1:
        y_true = y_true.unsqueeze(-1)
    if collision_mask.dim() == y_true.dim() - 1:
        collision_mask = collision_mask.unsqueeze(-1)
    
    # 정상 지점과 충돌 지점 마스크
    normal_mask = 1.0 - collision_mask
    
    # 1. 정상 지점에 대한 Evidence Loss (원본 점수 사용)
    loss_nll_normal = NIG_NLL(y_true, gamma, v, alpha, beta, reduce=False, eps=eps)
    loss_reg_normal = NIG_Reg(y_true, gamma, v, alpha, beta, reduce=False, kl=False)
    evidence_loss_normal = (loss_nll_normal + coeff * loss_reg_normal) * normal_mask
    
    # 2. 충돌 지점에 대한 Evidence Loss (점수 0을 타겟으로)
    collision_target = torch.zeros_like(y_true)
    loss_nll_collision = NIG_NLL(collision_target, gamma, v, alpha, beta, reduce=False, eps=eps)
    loss_reg_collision = NIG_Reg(collision_target, gamma, v, alpha, beta, reduce=False, kl=False)
    evidence_loss_collision = (loss_nll_collision + coeff * loss_reg_collision) * collision_mask
    
    # 3. 가중치 결합
    # 정상 지점: 전체 가중치 (1.0)
    # 충돌 지점: collision_weight만큼만 반영 (너무 강하지 않게)
    total_loss = evidence_loss_normal.mean() + collision_weight * evidence_loss_collision.mean()
    
    return total_loss


def MT_EvidentialRegressionLoss(y_true, evidential_output, coeff=1.0, eps=1e-8):
    """
    MT-ENet (Improving Evidential Deep Learning via Multi-task Learning) 통합 Loss 함수
    
    전체 손실 함수: L_total = L_NLL + L_mse^* + c * L_R
    
    Args:
        y_true: Ground truth values (torch.Tensor)
        evidential_output: Model output containing [gamma, v, alpha, beta] (torch.Tensor)
        coeff: Coefficient for evidence regularizer (float, default=1.0)
        eps: Small value for numerical stability (float, default=1e-8)
    
    Returns:
        Total MT-ENet loss
    """
    # 4개의 출력 파라미터 분리 [cite: 57, 79]
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    if y_true.dim() == evidential_output.dim() - 1:
        y_true = y_true.unsqueeze(-1)

    # 1. NLL Loss [cite: 96]
    loss_nll = NIG_NLL(y_true, gamma, v, alpha, beta, eps=eps)
    
    # 2. Lipschitz Modified MSE Loss (MT-ENet 핵심 추가 요소) [cite: 186]
    loss_mse_star = Lipschitz_MSE(y_true, gamma, v, alpha, beta, eps=eps)
    
    # 3. Evidence Regularizer (L_R) [cite: 187, 188]
    # 기존 NIG_Reg 함수가 error * (2*v + alpha) 형태이므로 그대로 사용 가능
    loss_reg = NIG_Reg(y_true, gamma, v, alpha, beta, reduce=True, kl=False)
    
    # 최종 MT-ENet 목적 함수
    return loss_nll + loss_mse_star + coeff * loss_reg


def Weighted_MT_EvidentialLoss(y_true, evidential_output, coeff=1.0, pos_weight=2.0, eps=1e-8):
    """
    SuctionNet 맞춤형 가중치 결합 MT-ENet Loss
    
    Suction 성공 지점(Positive)과 실패 지점(Negative)의 불균형을 고려한 가중치 적용 버전
    
    Args:
        y_true: Ground truth values (torch.Tensor)
        evidential_output: Model output containing [gamma, v, alpha, beta] (torch.Tensor)
        coeff: Coefficient for evidence regularizer (float, default=1.0)
        pos_weight: Weight for positive samples (y_true > 0.5) (float, default=2.0)
        eps: Small value for numerical stability (float, default=1e-8)
    
    Returns:
        Weighted MT-ENet loss
    """
    # 4개의 출력 파라미터 분리
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    if y_true.dim() == evidential_output.dim() - 1:
        y_true = y_true.unsqueeze(-1)

    # 가중치 맵 생성 (성공 지점에 더 큰 가중치)
    # y_true와 동일한 형태로 weights 생성하여 차원 일관성 보장
    weights = torch.where(y_true > 0.5, 
                         torch.tensor(pos_weight, device=y_true.device, dtype=y_true.dtype),
                         torch.tensor(1.0, device=y_true.device, dtype=y_true.dtype))
    
    # 1. NLL Loss with weights
    loss_nll = NIG_NLL(y_true, gamma, v, alpha, beta, reduce=False, eps=eps)
    # 차원 일관성 보장: loss_nll과 weights의 형태가 일치하도록 조정
    # reduce=False일 때 loss_nll은 입력과 동일한 형태를 유지하므로, 
    # weights와 브로드캐스팅이 가능하지만 명시적으로 차원을 맞춤
    if loss_nll.shape != weights.shape:
        # 마지막 차원이 1인 경우 squeeze/unsqueeze로 맞춤
        if loss_nll.dim() == weights.dim() - 1 and weights.shape[-1] == 1:
            weights = weights.squeeze(-1)
        elif weights.dim() == loss_nll.dim() - 1 and loss_nll.shape[-1] == 1:
            loss_nll = loss_nll.squeeze(-1)
    loss_nll = (loss_nll * weights).mean()
    
    # 2. Lipschitz Modified MSE Loss with weights
    loss_mse_star = Lipschitz_MSE(y_true, gamma, v, alpha, beta, reduce=False, eps=eps)
    # 차원 일관성 보장
    weights_mse = weights
    if loss_mse_star.shape != weights_mse.shape:
        if loss_mse_star.dim() == weights_mse.dim() - 1 and weights_mse.shape[-1] == 1:
            weights_mse = weights_mse.squeeze(-1)
        elif weights_mse.dim() == loss_mse_star.dim() - 1 and loss_mse_star.shape[-1] == 1:
            loss_mse_star = loss_mse_star.squeeze(-1)
    # MSE 가중치를 0.5 정도로 주어 과적합 방지 2/3 
    lambda_mse = 0.5
    
    loss_mse_star = (loss_mse_star * weights_mse).mean() * lambda_mse
    
    # 3. Evidence Regularizer with weights
    loss_reg = NIG_Reg(y_true, gamma, v, alpha, beta, reduce=False, kl=False)
    # 차원 일관성 보장
    weights_reg = weights
    if loss_reg.shape != weights_reg.shape:
        if loss_reg.dim() == weights_reg.dim() - 1 and weights_reg.shape[-1] == 1:
            weights_reg = weights_reg.squeeze(-1)
        elif weights_reg.dim() == loss_reg.dim() - 1 and loss_reg.shape[-1] == 1:
            loss_reg = loss_reg.squeeze(-1)
    loss_reg = (loss_reg * weights_reg).mean()
    
    # 최종 Weighted MT-ENet 목적 함수
    return loss_nll + loss_mse_star + coeff * loss_reg


def kl_beta_to_uniform(alpha_beta, eps=1e-8):
    """
    KL( Beta(alpha, beta) || Beta(1, 1) )

    Args:
        alpha_beta (torch.Tensor): (B, 2) 텐서. [:, 0]는 alpha, [:, 1]는 beta
    """
    # 안정성을 위해 작은 값 추가
    alpha_beta = alpha_beta + eps
    
    # alpha와 beta 분리
    alpha = alpha_beta[:, 0].unsqueeze(1) # (B, 1)
    beta = alpha_beta[:, 1].unsqueeze(1)  # (B, 1)
    
    # alpha0 = alpha + beta (K=2)
    alpha0 = alpha_beta.sum(dim=1, keepdim=True)  # (B, 1)

    # 1. log Beta Function 계산 (log B(alpha, beta))
    # log B(alpha, beta) = lgamma(alpha) + lgamma(beta) - lgamma(alpha + beta)
    logB_alpha_beta = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha0)
    logB_alpha_beta = logB_alpha_beta.squeeze(1) # (B,)

    # 2. 다이감마 함수 (Digamma function, ψ)를 사용한 KL 발산 계산
    # KL = logB(1) - logB(alpha, beta) + Σ (α_k - 1)(ψ(α_k) - ψ(α0))

    # 첫 번째 항: logB(1) - logB(alpha, beta)
    kl_part1 = -logB_alpha_beta # (B,)

    # 두 번째 항: (α - 1)(ψ(α) - ψ(α+β)) + (β - 1)(ψ(β) - ψ(α+β))
    
    # ψ(α) - ψ(α+β)
    digamma_alpha = torch.digamma(alpha) - torch.digamma(alpha0) 
    # ψ(β) - ψ(α+β)
    digamma_beta = torch.digamma(beta) - torch.digamma(alpha0) 
    
    # (α - 1) * (ψ(α) - ψ(α+β))
    term_alpha = (alpha - 1.0) * digamma_alpha 
    # (β - 1) * (ψ(β) - ψ(α+β))
    term_beta = (beta - 1.0) * digamma_beta 
    
    kl_part2 = (term_alpha + term_beta).squeeze(1) # (B,)
    
    kl = kl_part1 + kl_part2

    return kl


def evidential_loss(alpha, beta, y, lam=0.2,eps=1e-8):
    # y: (B,) in {0,1}
    # S = alpha + beta
    # p = alpha / (S + 1e-8)
    y = y.view(-1)
    if y.dtype != torch.long:
        y = y.long()
    
    # 1. alpha와 beta를 하나의 (B, 2) 텐서로 만듭니다.
    alpha_beta = torch.stack([alpha, beta], dim=1) # (B, 2) 텐서 생성
    alpha_beta = alpha_beta.clamp_min(eps)         # alpha > 0 보장

    #alpha_beta = torch.stack([alpha, beta], dim=1)
    S = alpha_beta.sum(dim=1) # (B,)

    #alpha_y = alpha_beta[torch.arange(y.size(0), device=y.device), y]
    alpha_y = torch.where(y == 1, alpha, beta)
    #alpha = alpha.clamp_min(eps)  # Dirichlet는 >0 필요

    uce = torch.digamma(S) - torch.digamma(alpha_y)
    reg = kl_beta_to_uniform(alpha_beta)          # ← Uniform prior로 끌어당김
    # print('S:',S)
    # print('P:',p)
    batch_loss = uce + lam * reg
    return batch_loss.mean()


def weighted_mse_loss(pred, target, weight_val=2.0):
    # 2. 그 상태에서 MSE 계산
    raw_loss = (pred - target) ** 2
    # 3. 가중치 적
    weights = torch.where(target > 0.001, weight_val, 1.0)
    return (raw_loss * weights).mean()

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, logits=True, reduce=True):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.reduce = reduce
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, inputs, targets):
        if self.logits:
            BCE_loss = self.bce(inputs, targets)
        else:
            BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
            
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss

        if self.reduce:
            return torch.mean(F_loss)
        else:
            return F_loss

class AleatoricLoss(nn.Module):

    def __init__(self, is_log_sigma, res_loss='l2', nb_samples=10):
        super().__init__()
        self.is_log_sigma = is_log_sigma
        self.nb_samples = nb_samples
        self.ignore_index=255
        self.res_loss = res_loss

    def forward(self, logits, sigma, target):
        if logits.dim() > target.dim():
            logits = logits.squeeze(-1)
        if sigma.dim() > target.dim():
            sigma = sigma.squeeze(-1)
        
        if self.res_loss == 'l2':
            loss1 = torch.mul(torch.exp(-sigma), F.mse_loss(logits, target, reduction='none'))
        elif self.res_loss == 'l1':
            loss1 = torch.mul(torch.exp(-sigma), F.l1_loss(logits, target, reduction='none'))
        else:
            raise Exception("Invalid residual loss")
        loss2 = sigma
        loss = (0.5 * (loss1 + loss2)).mean()
        return loss

