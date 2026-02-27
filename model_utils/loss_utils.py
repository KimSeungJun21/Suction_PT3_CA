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
        kl_val = KL_NIG(gamma, v, alpha, beta, gamma, torch.tensor(omega).to(y.device), 1 + omega, beta)
        reg = error * kl_val
    else:
        # Evidence 기반의 규제항
        evi = 2 * v + alpha
        reg = error * evi

    if reduction == 'mean':
        return torch.mean(reg)
    elif reduction == 'sum':
        return torch.sum(reg)
    else: # 'none'
        return reg

# ✅ 수정됨: 가중치(pos_weight) 적용 버전으로 통합
def EvidentialRegressionLoss(y_true, evidential_output, coeff=1.0, pos_weight=1.0):
    """
    Args:
        y_true: 실제 라벨 (B, N) 또는 (B, N, 1)
        evidential_output: 모델 출력 (B, N, 4) -> [gamma, v, alpha, beta]
        coeff: Regularization 항의 계수
        pos_weight: 0이 아닌(유효한 흡착) 데이터에 부여할 가중치. 
                    (1.0이면 가중치 없음, >1.0이면 0이 아닌 데이터 중요도 증가)
    """
    # 이전에 만든 DenseNormalGamma 레이어의 출력을 4개로 쪼개기
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    # 차원 맞추기 (B, N) -> (B, N, 1)
    if y_true.dim() == evidential_output.dim() - 1:
        y_true = y_true.unsqueeze(-1)

    # 1. 개별 포인트별 Loss 계산 (Reduction='none'으로 호출)
    loss_nll = NIG_NLL(y_true, gamma, v, alpha, beta, reduction='none')
    loss_reg = NIG_Reg(y_true, gamma, v, alpha, beta, reduction='none')
    
    total_pointwise_loss = loss_nll + coeff * loss_reg

    # 2. 가중치 마스크 생성 (Data Imbalance 해결)
    # y_true > 1e-4 (부동소수점 고려 0초과) 인 지점에 pos_weight 부여
    weight_mask = torch.ones_like(y_true)
    if pos_weight != 1.0:
        active_mask = y_true > 1e-4
        weight_mask[active_mask] = 1.0 + (pos_weight - 1.0) * y_true[active_mask]
    
    # 3. 가중치 적용 후 평균 계산
    weighted_loss = (total_pointwise_loss * weight_mask).mean()
    
    return weighted_loss

def weighted_mse_loss(pred_score_logit, y_true, pos_weight=1.0):
    """
    pred_score_logit: 모델 출력 (B, N, 1)
    y_true: GT 정답 (B, N)
    """
    # 1. 차원 맞추기: (B, N, 1) -> (B, N)
    pred = pred_score_logit.squeeze(-1)
    y_true = y_true.squeeze(-1)
    # [주의] 만약 모델 출력층에 Sigmoid를 안 걸었다면 여기서 걸어줍니다.
    # pred = torch.sigmoid(pred) 

    # 2. PyTorch 내장 MSE Loss 계산 (가중치를 곱해야 하므로 평균내지 않고 보존)
    mse = F.mse_loss(pred, y_true, reduction='none') # 결과 shape: (B, N)

    # 3. 예전에 쓰시던 점수 비례 가중치(weight_mask) 적용
    if pos_weight != 1.0:
        weight_mask = torch.ones_like(y_true)
        active_mask = y_true > 1e-4
        weight_mask[active_mask] = 1.0 + (pos_weight - 1.0) * y_true[active_mask]
        
        # MSE에 가중치 곱하기
        mse = mse * weight_mask

    # 4. 최종 평균(mean) 반환
    return mse.mean()


def kl_dirichlet_to_uniform(alpha, eps=1e-8):
    """
    KL( Dir(alpha) || Dir(1,...,1) )
    입력 alpha: (B, N, K)
    출력 kl: (B, N)
    """
    alpha = alpha + eps
    # dim=1 대신 dim=-1을 사용하여 마지막 클래스 차원을 기준으로 연산
    alpha0 = alpha.sum(dim=-1, keepdim=True)  # (B, N, 1)

    # log B(alpha)
    logB_alpha = torch.lgamma(alpha).sum(dim=-1) - torch.lgamma(alpha0).squeeze(-1)
    
    # KL 연산
    kl = -logB_alpha + ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(alpha0))).sum(dim=-1)

    return kl

def kl_dirichlet_to_label(alpha, y, alpha_base=1.0, alpha_delta=9.0, eps=1e-8):
    """
    KL( Dir(alpha_pred) || Dir(alpha_target(y)) )
    입력 alpha: (B, N, K)
    입력 y: (B, N)
    출력 kl: (B, N)
    """
    alpha = alpha + eps
    K = alpha.size(-1) # 마지막 차원이 클래스 개수(2)
    alpha0 = alpha.sum(dim=-1, keepdim=True)  # (B, N, 1)

    # 1) 타깃 Dirichlet 파라미터 생성 (3D 텐서에는 one_hot이 훨씬 깔끔하고 버그가 없습니다)
    y_one_hot = F.one_hot(y, num_classes=K).float() # (B, N, K)
    beta = torch.full_like(alpha, alpha_base) + (y_one_hot * alpha_delta)
    beta = beta + eps
    beta0 = beta.sum(dim=-1, keepdim=True) # (B, N, 1)

    # 2) log B(alpha), log B(beta)
    logB_alpha = torch.lgamma(alpha).sum(dim=-1) - torch.lgamma(alpha0).squeeze(-1)
    logB_beta  = torch.lgamma(beta).sum(dim=-1)  - torch.lgamma(beta0).squeeze(-1)

    # 3) KL = logB(beta) - logB(alpha) + Σ (α_k - β_k)(ψ(α_k) - ψ(α0))
    digamma_alpha  = torch.digamma(alpha)
    digamma_alpha0 = torch.digamma(alpha0)

    kl = (logB_beta - logB_alpha) + \
         ((alpha - beta) * (digamma_alpha - digamma_alpha0)).sum(dim=-1)

    return kl # (B,)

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

class FocalEvidenceLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, logits=True, reduce=True):
        super(FocalEvidenceLoss, self).__init__()
        self.eps = 1e-8
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.reduce = reduce
        self.lam=1e-3

    def get_uncertainties(self,evi_alpha):
        """
        evi_alpha: 모델이 출력한 (B, N, 2) 형태의 텐서
        반환값: epistemic (B, N), aleatoric (B, N)
        """
        # 1. 총 증거량(S)과 클래스 개수(K)
        S = evi_alpha.sum(dim=-1) # [B, N]
        K = evi_alpha.size(-1)    # 2 (충돌/비충돌)
        
        # ==========================================
        # 1. Epistemic Uncertainty (모델 불확실성)
        # ==========================================
        # 증거(S)가 부족할수록 1에 가까워지고, 증거가 많을수록 0에 가까워짐
        epistemic = K / S  # [B, N]
        
        # ==========================================
        # 2. Aleatoric Uncertainty (데이터 불확실성)
        # ==========================================
        # 확률 예측값(p) 계산
        prob = evi_alpha / S.unsqueeze(-1) # [B, N, 2]
        
        # 엔트로피 계산: -sum(p * log(p))
        entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=-1) # [B, N]
        
        # (선택) 값을 0 ~ 1 사이로 보기 좋게 정규화 (log(K)로 나눔)
        aleatoric = entropy / torch.log(torch.tensor(K, dtype=torch.float32, device=evi_alpha.device))
        
        return epistemic, aleatoric

    def forward(self, inputs, targets,exe_type='ID'):
        evi_alpha = inputs + self.eps
        S = evi_alpha.sum(dim=-1)
        targets_long = targets.long()
        alpha_y = torch.gather(evi_alpha, dim=-1, index=targets_long.unsqueeze(-1)).squeeze(-1)
        BCE_loss=torch.digamma(S) - torch.digamma(alpha_y)
        # KL regularizer
        if exe_type == 'ID':
            kl = kl_dirichlet_to_label(evi_alpha, targets_long)
        elif exe_type == 'OOD':
            kl = kl_dirichlet_to_uniform(evi_alpha)

        total_evi_loss = BCE_loss + self.lam * kl

        pt = alpha_y/S
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        F_loss = alpha_t * (1-pt)**self.gamma * total_evi_loss

        epistemic, aleatoric =self.get_uncertainties(evi_alpha)
        if self.reduce:
            return torch.mean(F_loss),epistemic, aleatoric
        else:
            return F_loss,epistemic, aleatoric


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
