import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def MSE(y, y_, reduce=True):
    # 첫 번째 차원(배치)을 제외한 나머지 차원들에 대해 평균
    mse = torch.mean((y - y_)**2, dim=list(range(1, len(y.shape))))
    return torch.mean(mse) if reduce else mse

def Weighted_MSE_Proportional(y_true, y_pred, pos_weight=1.0, threshold=1e-4, reduction='mean'):
    """
    Args:
        y_true: 실제 라벨 (B, N) 또는 (B,)
        y_pred: 모델 출력 (B, 2) -> [Score, Uncertainty] 혹은 (B, N, 2)
        pos_weight: 가중치 배수
    """
    # 1. 모델 출력(y_pred)에서 예측값만 추출
    # 마지막 차원이 2이든 4이든, 첫 번째 채널([..., 0])이 보통 예측값(gamma/score)입니다.
    if y_pred.shape[-1] > 1:
        y_pred_score = y_pred[..., 0:1] # 마지막 차원을 1로 유지하며 슬라이싱
    else:
        y_pred_score = y_pred

    # 2. 라벨(y_true) 차원을 예측값과 맞추기
    if y_true.dim() == y_pred_score.dim() - 1:
        y_true = y_true.unsqueeze(-1)
    
    # 데이터 타입 맞추기
    y_true = y_true.float()
    y_pred_score = y_pred_score.float()

    # 3. 개별 요소별 MSE 계산
    mse = (y_pred_score - y_true)**2

    # 4. 가중치 마스크 생성 (정답 y_true 기준)
    weight_mask = torch.ones_like(y_true)
    
    if pos_weight != 1.0:
        active_mask = y_true > threshold
        # 실제 값이 클수록 가중치 증가: 1.0 + (pos_weight - 1) * y_true
        weight_mask[active_mask] = 1.0 + (pos_weight - 1.0) * y_true[active_mask]

    # 5. 가중치 적용
    weighted_mse = mse * weight_mask

    # 6. Reduction
    if reduction == 'mean':
        return torch.mean(weighted_mse)
    elif reduction == 'sum':
        return torch.sum(weighted_mse)
    else:
        return weighted_mse
    
    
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

def NIG_NLL(y, gamma, v, alpha, beta, reduce=True):
    twoBlambda = 2 * beta * (1 + v)

    nll = 0.5 * torch.log(np.pi / v) \
        - alpha * torch.log(twoBlambda) \
        + (alpha + 0.5) * torch.log(v * (y - gamma)**2 + twoBlambda) \
        + torch.lgamma(alpha) \
        - torch.lgamma(alpha + 0.5)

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

# ✅ 수정됨: reduce(bool) 대신 reduction(str)을 받도록 변경하여 'none' 지원
def NIG_NLL(y, gamma, v, alpha, beta, reduction='mean'):
    twoBlambda = 2 * beta * (1 + v)

    nll = 0.5 * torch.log(np.pi / v) \
        - alpha * torch.log(twoBlambda) \
        + (alpha + 0.5) * torch.log(v * (y - gamma)**2 + twoBlambda) \
        + torch.lgamma(alpha) \
        - torch.lgamma(alpha + 0.5)

    if reduction == 'mean':
        return torch.mean(nll)
    elif reduction == 'sum':
        return torch.sum(nll)
    else: # 'none'
        return nll

# ✅ 수정됨: reduction(str) 지원 추가
def NIG_Reg(y, gamma, v, alpha, beta, omega=0.01, reduction='mean', kl=False):
    error = torch.abs(y - gamma)

    if kl:
        # 특정 타겟 분포와의 KL를 규제항으로 사용
        # [수정된 부분] Float 값들을 Tensor로 만들고 device를 맞춰줍니다.
        v_prior = torch.tensor(omega, dtype=gamma.dtype, device=gamma.device)
        alpha_prior = torch.tensor(1.0 + omega, dtype=gamma.dtype, device=gamma.device)
        
        # 특정 타겟 분포와의 KL를 규제항으로 사용
        kl_val = KL_NIG(gamma, v, alpha, beta, gamma, v_prior, alpha_prior, beta)
        reg = error * kl_val
    else:
        # Evidence 기반의 규제항
        # evi = 2 * v + alpha
        # reg = error * evi
        evi = v + 2*alpha
        reg = error * evi

    if reduction == 'mean':
        return torch.mean(reg)
    elif reduction == 'sum':
        return torch.sum(reg)
    else: # 'none'
        return reg

def modified_mse(gamma, nu, alpha, beta, target, reduction='mean'):
    """
    Lipschitz MSE loss of the "Improving evidential deep learning via multi-task learning."

    Args:
        gamma ([FloatTensor]): the output of the ENet.
        nu ([FloatTensor]): the output of the ENet.
        alpha ([FloatTensor]): the output of the ENet.
        beta ([FloatTensor]): the output of the ENet.
        target ([FloatTensor]): true labels.
        reduction (str, optional): . Defaults to 'mean'.

    Returns:
        [FloatTensor]: The loss value. 
    """
    mse = (gamma-target)**2
    c = get_mse_coef(gamma, nu, alpha, beta, target).detach()
    modified_mse = mse*c
    if reduction == 'mean': 
        return modified_mse.mean()
    elif reduction == 'sum':
        return modified_mse.sum()
    else:
        return modified_mse

def get_mse_coef(gamma, nu, alpha, beta, y):
    """
    Return the coefficient of the MSE loss for each prediction.
    By assigning the coefficient to each MSE value, it clips the gradient of the MSE
    based on the threshold values U_nu, U_alpha, which are calculated by check_mse_efficiency_* functions.

    Args:
        gamma ([FloatTensor]): the output of the ENet.
        nu ([FloatTensor]): the output of the ENet.
        alpha ([FloatTensor]): the output of the ENet.
        beta ([FloatTensor]): the output of the ENet.
        y ([FloatTensor]): true labels.

    Returns:
        [FloatTensor]: [0.0-1.0], the coefficient of the MSE for each prediction.
    """
    alpha_eff = check_mse_efficiency_alpha(gamma, nu, alpha, beta, y)
    nu_eff = check_mse_efficiency_nu(gamma, nu, alpha, beta, y)
    delta = (gamma - y).abs()
    min_bound = torch.min(nu_eff, alpha_eff).min()
    c = (min_bound.sqrt()/delta).detach()
    return torch.clip(c, min=False, max=1.)

def check_mse_efficiency_alpha(gamma, nu, alpha, beta, y, reduction='mean'):
    """
    Check the MSE loss (gamma - y)^2 can make negative gradients for alpha, which is
    a pseudo observation of the normal-inverse-gamma. We can use this to check the MSE
    loss can success(increase the pseudo observation, alpha).
    
    Args:
        gamma, nu, alpha, beta(torch.Tensor) output values of the evidential network
        y(torch.Tensor) the ground truth
    
    Return:
        partial f / partial alpha(numpy.array) 
        where f => the NLL loss (BayesianDTI.loss.MarginalLikelihood)
    
    """
    delta = (y-gamma)**2
    right = (torch.exp((torch.digamma(alpha+0.5)-torch.digamma(alpha))) - 1)*2*beta*(1+nu) / nu

    return (right).detach()


def check_mse_efficiency_nu(gamma, nu, alpha, beta, y):
    """
    Check the MSE loss (gamma - y)^2 can make negative gradients for nu, which is
    a pseudo observation of the normal-inverse-gamma. We can use this to check the MSE
    loss can success(increase the pseudo observation, nu).
    
    Args:
        gamma, nu, alpha, beta(torch.Tensor) output values of the evidential network
        y(torch.Tensor) the ground truth
    
    Return:
        partial f / partial nu(torch.Tensor) 
        where f => the NLL loss (BayesianDTI.loss.MarginalLikelihood)
    """
    gamma, nu, alpha, beta = gamma.detach(), nu.detach(), alpha.detach(), beta.detach()
    nu_1 = (nu+1)/nu
    return (beta*nu_1/alpha)


# # ✅ 수정됨: 가중치(pos_weight) 적용 버전으로 통합
# def EvidentialRegressionLoss(y_true, evidential_output, coeff=1.0, pos_weight=1.0):
#     """
#     Args:
#         y_true: 실제 라벨 (B, N) 또는 (B, N, 1)
#         evidential_output: 모델 출력 (B, N, 4) -> [gamma, v, alpha, beta]
#         coeff: Regularization 항의 계수
#         pos_weight: 0이 아닌(유효한 흡착) 데이터에 부여할 가중치. 
#                     (1.0이면 가중치 없음, >1.0이면 0이 아닌 데이터 중요도 증가)
#     """
#     # 이전에 만든 DenseNormalGamma 레이어의 출력을 4개로 쪼개기
#     units = evidential_output.shape[-1] // 4
#     gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
#     # 차원 맞추기 (B, N) -> (B, N, 1)
#     if y_true.dim() == evidential_output.dim() - 1:
#         y_true = y_true.unsqueeze(-1)

#     # 1. 개별 포인트별 Loss 계산 (Reduction='none'으로 호출)
#     loss_nll = NIG_NLL(y_true, gamma, v, alpha, beta, reduction='none')
#     loss_reg = NIG_Reg(y_true, gamma, v, alpha, beta, reduction='none')
    
#     total_pointwise_loss = loss_nll + coeff * loss_reg

#     # 2. 가중치 마스크 생성 (Data Imbalance 해결)
#     # y_true > 1e-4 (부동소수점 고려 0초과) 인 지점에 pos_weight 부여
#     weight_mask = torch.ones_like(y_true)
#     if pos_weight != 1.0:
#         active_mask = y_true > 1e-4
#         weight_mask[active_mask] = 1.0 + (pos_weight - 1.0) * y_true[active_mask]
    
#     # 3. 가중치 적용 후 평균 계산
#     weighted_loss = (total_pointwise_loss * weight_mask).mean()
    
#     return weighted_loss

def EvidentialRegressionLoss(y_true, evidential_output, coeff=1.0, lambda_u=0.1, pos_weight=1.0):
    """
    Args:
        y_true: 실제 라벨 (B, N) 또는 (B, N, 1)
        evidential_output: 모델 출력 (B, N, 4) -> [gamma, v, alpha, beta]
        coeff: 기존 Evidence Regularization (L^R) 항의 계수
        lambda_u: [신규] Uncertainty Regularization (L^U) 항의 계수 (논문의 lambda_1)
        pos_weight: 0이 아닌(유효한 흡착) 데이터에 부여할 가중치. 
                    (1.0이면 가중치 없음, >1.0이면 0이 아닌 데이터 중요도 증가)
    """
    # 1. 이전에 만든 DenseNormalGamma 레이어의 출력을 4개로 쪼개기
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    # 차원 맞추기 (B, N) -> (B, N, 1)
    if y_true.dim() == evidential_output.dim() - 1:
        y_true = y_true.unsqueeze(-1)

    # 2. 기존 ERN의 개별 포인트별 Loss 계산 (Reduction='none')
    loss_nll = NIG_NLL(y_true, gamma, v, alpha, beta, reduction='none')
    loss_reg = NIG_Reg(y_true, gamma, v, alpha, beta, reduction='none')
    
    # =====================================================================
    # 3. [새로 추가된 부분] 불확실성 규제항 L^U 계산 (Eq. 17)
    # 수식: L^U = -|y - gamma| * log(exp(alpha - 1) - 1)
    # =====================================================================
    # (1) alpha - 1 이 0 이하가 되어 NaN이 발생하는 것을 방지
    alpha_minus_1 = torch.clamp(alpha - 1.0, min=1e-6)
    
    # (2) 수치적 안정성을 위한 Inverse SoftPlus 구현
    # alpha가 클 때(>20) exp() 오버플로우를 방지하기 위해 근사치(x)를 그대로 사용하고,
    # 작을 때는 정밀도 감소를 막기 위해 expm1(exp(x)-1) 함수 사용
    o_alpha = torch.where(
        alpha_minus_1 > 20.0, 
        alpha_minus_1, 
        torch.log(torch.expm1(alpha_minus_1) + 1e-8)
    )
    
    # (3) 최종 L^U 계산
    loss_u = - torch.abs(y_true - gamma) * o_alpha
    # =====================================================================

    # 4. 전체 Point-wise Loss 결합 (NLL + L^R + L^U)
    total_pointwise_loss = loss_nll + coeff * loss_reg + lambda_u * loss_u

    # 5. 가중치 마스크 생성 (Data Imbalance 해결)
    # y_true > 1e-4 (부동소수점 고려 0초과) 인 지점에 pos_weight 부여
    weight_mask = torch.ones_like(y_true)
    if pos_weight != 1.0:
        active_mask = y_true > 1e-4
        weight_mask[active_mask] = 1.0 + (pos_weight - 1.0) * y_true[active_mask]
    
    # 6. 가중치 적용 후 평균 계산
    weighted_loss = (total_pointwise_loss * weight_mask).mean()
    
    return weighted_loss


def MT_EvidentialRegressionLoss(y_true, evidential_output, coeff_reg=0.1, coeff_mse=1.0, pos_weight=1.0):
    # 1. 모델 출력을 4개의 파라미터로 쪼개기
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    # 차원 맞추기
    if y_true.dim() == evidential_output.dim() - 1:
        y_true = y_true.unsqueeze(-1)

    # 2. 개별 포인트별 3가지 Loss 계산 (reduction='none')
    loss_nll = NIG_NLL(y_true, gamma, v, alpha, beta, reduction='none')
    loss_reg = NIG_Reg(y_true, gamma, v, alpha, beta, reduction='none')
    loss_mse = modified_mse(gamma, v, alpha, beta, y_true, reduction='none')
    
    # 3. 가중치 마스크 생성 (Data Imbalance 해결)
    weight_mask = torch.ones_like(y_true)
    if pos_weight != 1.0:
        active_mask = y_true > 1e-4
        weight_mask[active_mask] = 1.0 + (pos_weight - 1.0) * y_true[active_mask]
    
    # 🌟 [핵심 변경 사항] 가중치를 분리해서 적용!
    # NLL과 MSE(정답 맞추기)에는 마스크를 곱해서 집중적으로 오차를 줄임
    weighted_nll = loss_nll * weight_mask
    weighted_mse = loss_mse * weight_mask
    
    # 규제항(Reg)에는 마스크를 곱하지 않음! (과도한 불확실성 폭발 방지)
    # 소수 데이터라도 동일한 잣대로만 규제함
    weighted_reg = loss_reg * 1.0 
    
    # 4. 3개의 Loss 합치고 평균 내기
    weighted_total_loss = (weighted_nll) + (coeff_reg * weighted_reg) + (coeff_mse * weighted_mse)
    
    return weighted_total_loss.mean()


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

class AutomaticWeightedLoss(nn.Module):
    def __init__(self, num_tasks=2):
        super(AutomaticWeightedLoss, self).__init__()
        # 학습 가능한 파라미터 s (초기값은 0으로 설정)
        # s = log(sigma^2) 입니다.
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))

    def forward(self, loss_edl, loss_coll):
        # 1. Grasp Score (Regression 성격)
        s1 = self.log_vars[0]
        # 논문 수식: 0.5 * exp(-s1) * L1 + 0.5 * s1
        loss1 = 0.5 * torch.exp(-s1) * loss_edl + 0.5 * s1
        
        # 2. Collision (Classification 성격)
        s2 = self.log_vars[1]
        # 논문 수식: exp(-s2) * L2 + 0.5 * s2
        loss2 = torch.exp(-s2) * loss_coll + 0.5 * s2
        
        return loss1 + loss2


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
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        F_loss = alpha_t * (1-pt)**self.gamma * BCE_loss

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


# class DWAMultiTaskLoss(nn.Module):
#     def __init__(self, num_tasks=2, temperature=2.0):
#         super(DWAMultiTaskLoss, self).__init__()
#         self.num_tasks = num_tasks
#         self.temperature = temperature # 논문에서 권장하는 T=2.0
#         self.current_weights = 0
#         # 이전 2개 에포크의 평균 Loss를 저장할 버퍼 (초기값 1.0)
#         self.register_buffer('loss_t1', torch.ones(num_tasks)) # 바로 직전 에포크
#         self.register_buffer('loss_t2', torch.ones(num_tasks)) # 2단계 전 에포크
        
#     def forward(self, loss_edl, loss_coll, epoch):
#         # 현재 배치의 Loss들
#         losses = torch.stack([loss_edl, loss_coll])
        
#         # 에포크 0, 1일 때는 비교할 과거 데이터가 없으므로 가중치를 동등하게 1.0 부여
#         if epoch < 2:
#             weights = torch.ones(self.num_tasks, device=losses.device)
#         else:
#             # 1. Loss 감소율(Descending rate) 계산: w = L(t-1) / L(t-2)
#             # ERN Loss가 음수일 수 있으므로 크기(비율)만 보기 위해 절댓값(abs) 취함
#             rate = torch.abs(self.loss_t1) / (torch.abs(self.loss_t2) + 1e-8)
            
#             # 2. 논문의 DWA Softmax 수식 적용: M * exp(r / T) / sum(exp(r / T))
#             exp_rate = torch.exp(rate / self.temperature)
#             weights = self.num_tasks * exp_rate / torch.sum(exp_rate)
            
#         # 🔥 핵심: 가중치(weights)를 통한 역전파 차단! (가중치는 상수로만 취급)
#         weights = weights.detach() 
#         self.current_weights = weights

#         # 3. 최종 Loss 결합
#         total_loss = weights[0] * loss_edl + weights[1] * loss_coll
        
#         return total_loss

#     # 💡 학습 루프(Training Loop)에서 매 에포크가 끝날 때마다 호출해줘야 함!
#     def update_epoch_losses(self, current_epoch_avg_losses):
#         """
#         current_epoch_avg_losses: [해당 에포크의 평균 loss_edl, 평균 loss_coll] 리스트
#         """
#         self.loss_t2.copy_(self.loss_t1)
#         self.loss_t1.copy_(torch.tensor(current_epoch_avg_losses, dtype=torch.float32))


class DWAMultiTaskLoss(nn.Module):
    def __init__(self, num_tasks=2, temperature=2.0):
        super(DWAMultiTaskLoss, self).__init__()
        self.num_tasks = num_tasks
        self.temperature = temperature # 논문에서 권장하는 T=2.0
        self.edl_shift = 3.0     # 🔥 EDL Loss 음수 방지를 위한 Shift 값 (+3.0)
        self.current_weights = 0
        
        # 이전 2개 에포크의 평균 Loss를 저장할 버퍼 (초기값 1.0)
        self.register_buffer('loss_t1', torch.ones(num_tasks)) # 바로 직전 에포크
        self.register_buffer('loss_t2', torch.ones(num_tasks)) # 2단계 전 에포크
        
    def forward(self, loss_edl, loss_coll, epoch):
        # 현재 배치의 Loss들
        losses = torch.stack([loss_edl, loss_coll])
        
        # 에포크 0, 1일 때는 비교할 과거 데이터가 없으므로 가중치를 동등하게 1.0 부여
        if epoch < 2:
            weights = torch.ones(self.num_tasks, device=losses.device)
        else:
            # 1. Loss 감소율(Descending rate) 계산: w = L(t-1) / L(t-2)
            # 🔥 수정됨: update_epoch_losses에서 이미 양수로 만들었으므로 abs() 제거!
            # 부호 꼬임 없이 순수하게 Loss가 줄어든 '비율'만 정확히 계산합니다.
            rate = self.loss_t1 / (self.loss_t2 + 1e-8)
            
            # 2. 논문의 DWA Softmax 수식 적용: M * exp(r / T) / sum(exp(r / T))
            exp_rate = torch.exp(rate / self.temperature)
            weights = self.num_tasks * exp_rate / torch.sum(exp_rate)
            
        # 🔥 핵심: 가중치(weights)를 통한 역전파 차단! (가중치는 상수로만 취급)
        weights = weights.detach() 
        self.current_weights = weights

        # 3. 최종 Loss 결합
        # 주의: 역전파되는 실제 Loss에는 Shift를 적용하지 않아야 원본 Gradient가 100% 유지됩니다.
        total_loss = weights[0] * loss_edl + weights[1] * loss_coll
        
        return total_loss

    # 💡 학습 루프(Training Loop)에서 매 에포크가 끝날 때마다 호출해줘야 함!
    def update_epoch_losses(self, current_epoch_avg_losses):
        """
        current_epoch_avg_losses: [해당 에포크의 평균 loss_edl, 평균 loss_coll] 리스트
        """
        # 🔥 수정됨: EDL Loss(인덱스 0)에만 Shift 값을 더해 양수로 안전하게 띄워줍니다.
        safe_edl_loss = current_epoch_avg_losses[0] + self.edl_shift
        safe_coll_loss = current_epoch_avg_losses[1]
        
        safe_losses = [safe_edl_loss, safe_coll_loss]
        
        self.loss_t2.copy_(self.loss_t1)
        
        # device 일치를 위해 버퍼의 device 속성을 명시해주는 것이 안전합니다.
        self.loss_t1.copy_(torch.tensor(safe_losses, dtype=torch.float32, device=self.loss_t1.device))