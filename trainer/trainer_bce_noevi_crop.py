import os,sys
import random
import torch
import numpy as np
import wandb  # ✅ wandb 추가

os.environ.pop("BOOST_ROOT", None)

sys.path.insert(0, "/home/robot/Downloads/UISN-master/Pointcept-main")
sys.path.insert(0, "/home/robot/Downloads/UISN-master/MPT_cross_attention")


# ✅ Crop 버전으로 변경
from model_utils.data_loader_suctionnet_crop import PT_dataset, unified_collate_fn
from models.PT3_model import PointTransformerV3
from models.My_model import PTCrossATT
from functools import partial

from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
device = torch.device("cuda:0")
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CV_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True

class Config:
    data_dir: str = '/media/robot/72B2379FB23766AF/suctionnet/dataset'
    label_key: str = "label"
    val_ratio: float = 0.2
    batch_size: int = 2  # ✅ Crop 버전 메모리 사용량 증가로 인해 4로 설정
    accumulation_steps: int = 8  # ✅ Gradient Accumulation: 효과적 batch size = 4 * 4 = 16
    hidden: int = 64
    epochs: int = 30
    lr: float = 1e-4
    seed: int = 22
    save_dir: str = "./runs_PT_collision_improved"  # ✅ Collision 개선 모델 전용 경로
    pos_weight: float = 1.0
    wd: float = 1e-4
    # ✅ 3단계: Multi-task Loss 설정
    collision_loss_weight: float = 3.0  # λ 값 (2.0 ~ 5.0 권장)
    # ✅ 4단계: Hard Mining 설정
    hard_mining_threshold: float = 0.8  # 고득점 기준 (0.8 이상) - 골든 라인과 일치
    hard_mining_weight: float = 10.0  # 고득점 충돌 지점 가중치
    # ✅ wandb 설정 추가
    wandb_project: str = "cmes-PT"
    wandb_entity: str = None  # None이면 기본 사용자
    wandb_name: str = "cmes-PT-collision-improved"  # ✅ Collision 개선 모델 구분
# ---- Early Stopping ----
    patience: int = 50        # 개선 없음을 몇 epoch까지 허용할지
    min_delta_loss: float = 1e-4   # '개선'으로 인정할 최소 향상(accuracy 기준)
    stop_on_big_drop: bool = False  # 큰 폭 하락 시 즉시 중단할지
    drop_delta: float = 0.05        # 큰 폭 하락 정의(예: 5%p 하락)
    min_lr: float = 1e-6     # 최소 학습률
    t_max: int = 100   

CFG = Config()

# ====== 유틸 ======
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def time_stamp():
        t_local = time.localtime()
        t_str = f"| {t_local.tm_hour:>2}:{t_local.tm_min:>2}:{t_local.tm_sec:>2} |"
        return t_str

from collections.abc import Mapping, Sequence
def to_device(data, device):
    """
    딕셔너리나 리스트가 중첩되어 있어도 끝까지 파고들어서 
    모든 Tensor를 device로 옮겨주는 함수
    """
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    elif isinstance(data, Mapping):  # 딕셔너리인 경우 (scene, target, label 등)
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)): # 리스트인 경우
        return [to_device(d, device) for d in data]
    else:
        return data

# ====== 학습/평가 ======
def weighted_mse_loss(pred, target, weight_val=10.0):
    """
    Weighted MSE Loss: 성공률이 높은 샘플에 더 큰 가중치 부여
    Args:
        pred: 예측 값 (B, N)
        target: 타겟 값 (B, N)
        weight_val: 타겟이 0.001보다 클 때 적용할 가중치
    """
    raw_loss = (pred - target) ** 2
    weights = torch.where(target > 0.001, weight_val, 1.0)
    return (raw_loss * weights).mean()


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

    # log B(uniform) = log B(1, 1) = log( (Gamma(1)Gamma(1)) / Gamma(2) ) = log(1/1) = 0
    logB_uniform = 0.0

    # 2. 다이감마 함수 (Digamma function, ψ)를 사용한 KL 발산 계산
    # KL = logB(1) - logB(alpha, beta) + Σ (α_k - 1)(ψ(α_k) - ψ(α0))
    
    # 두 항으로 나눠서 계산
    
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

# ✅ 3단계: Focal Loss for Collision (불균형 데이터 대응)
class FocalLossCollision(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        """
        Focal Loss with Class-balanced Alpha
        
        Args:
            alpha: 충돌(1) 클래스에 대한 가중치 (0.75 권장)
            gamma: Focusing parameter (2.0 권장)
        
        수식:
            alpha_t = alpha if t=1 else (1-alpha)
            FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
        """
        super(FocalLossCollision, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets):
        """
        logits: (B, N) 또는 (B, N, 1) - Collision logits (sigmoid 전)
        targets: (B, N) - Collision labels (0 or 1)
        
        Returns:
            Focal Loss with Class-balanced Alpha
        """
        # 차원 정리
        if logits.dim() > targets.dim():
            logits = logits.squeeze(-1)
        
        # BCE Loss 계산
        BCE_loss = self.bce(logits, targets.float())  # (B, N)
        
        # 예측 확률 (pt)
        # pt = p if t=1 else (1-p), where p = sigmoid(logit)
        p = torch.sigmoid(logits)  # (B, N)
        pt = p * targets + (1 - p) * (1 - targets)  # (B, N)
        
        # Class-balanced Alpha: 충돌(1)에는 alpha, 비충돌(0)에는 (1-alpha)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)  # (B, N)
        
        # Focal Loss 계산
        F_loss = alpha_t * (1 - pt) ** self.gamma * BCE_loss  # (B, N)
        
        return F_loss.mean()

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
        
        # if self.is_log_sigma:
        #     distribution = d.Normal(logits, torch.exp(sigma))
        # else:
        #     distribution = d.Normal(logits, sigma + 1e-7)

        # # x_hat = distribution.rsample((self.nb_samples,))
        # # mc_expectation = F.softmax(x_hat, dim=2).mean(dim=0)
        # # log_probs = (mc_expectation + 1e-7).log()
        # # loss = F.nll_loss(log_probs, target, ignore_index=self.ignore_index)
        # x_hat = distribution.rsample((self.nb_samples,))

        # mc_expectation = x_hat.squeeze(-1).mean(dim=0)
        # log_probs = mc_expectation + 1e-7
        # loss = F.smooth_l1_loss(log_probs, target)
        if self.res_loss == 'l2':
            loss1 = torch.mul(torch.exp(-sigma), F.mse_loss(logits, target, reduction='none'))
        elif self.res_loss == 'l1':
            loss1 = torch.mul(torch.exp(-sigma), F.l1_loss(logits, target, reduction='none'))
        else:
            raise Exception("Invalid residual loss")
        loss2 = sigma
        loss = (0.5 * (loss1 + loss2)).mean()
        return loss



def train_loop():
    # Config에서 설정값 가져오기
    data_path = CFG.data_dir
    batch_size = CFG.batch_size
    accumulation_steps = CFG.accumulation_steps  # ✅ Gradient Accumulation steps
    max_epoch = CFG.epochs
    best_val_loss = float('inf')  # 최소 Loss 추적용 (무한대로 초기화)

    # ✅ Crop 버전 호환: logger 추가 (선택사항이지만 권장)
    try:
        from utils.logger import get_root_logger
        logger = get_root_logger(file_mode="a")
    except ImportError:
        print("Warning: utils.logger not found, using default logger")
        logger = None

    # ✅ Crop 버전 호환: log 파라미터 추가
    train_data = PT_dataset(data_path, camera='realsense', use_color=True, log=logger)
    valid_data = PT_dataset(data_path, split='test_seen', camera='realsense', use_color=True, log=logger)
    train_data_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            collate_fn=unified_collate_fn,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            prefetch_factor=2,
        )
    test_data_loader = torch.utils.data.DataLoader(
            valid_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=unified_collate_fn,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            prefetch_factor=2,
        )

    My_suction_model = PTCrossATT()

    #PT_model = PointTransformerV3()
    My_suction_model.to(device)

    # Regression 사용: SuctionNet의 정교한 점수를 활용하기 위해 MSE(Regression) 사용
    # weighted_mse_loss 함수를 사용하여 성공률이 높은 샘플에 더 큰 가중치 부여
    
    # ✅ 3단계: Focal Loss for Collision 초기화 (Class-balanced Alpha 적용)
    # alpha=0.75: 충돌(1) 샘플에 0.75, 비충돌(0) 샘플에 0.25 가중치 부여
    # → 충돌 샘플의 목소리를 3배 키워서 불균형 데이터 문제 해결
    focal_loss_collision = FocalLossCollision(alpha=0.75, gamma=2.0).to(device)


    set_seed(CFG.seed)
    os.makedirs(CFG.save_dir, exist_ok=True)
    
    # wandb 초기화 (에러 처리 포함)
    try:
        wandb.init(
            project=CFG.wandb_project,
            entity=CFG.wandb_entity,
            name=CFG.wandb_name,
            config={
                "data_dir": CFG.data_dir,
                "batch_size": CFG.batch_size,
                "accumulation_steps": CFG.accumulation_steps,
                "effective_batch_size": CFG.batch_size * CFG.accumulation_steps,  # ✅ 실제 효과적 batch size
                "epochs": CFG.epochs,
                "learning_rate": CFG.lr,
                "weight_decay": CFG.wd,
                "pos_weight": CFG.pos_weight,
                "patience": CFG.patience,
                "val_ratio": CFG.val_ratio,
                "seed": CFG.seed,
                "data_loader": "crop_version",  # ✅ Crop 버전 사용 표시
                # ✅ Collision Loss 설정
                "collision_loss_weight": CFG.collision_loss_weight,  # λ = 3.0 (Task Balance)
                "focal_alpha": 0.75,  # α = 0.75 (Class Balance: 충돌 샘플 가중치)
                "focal_gamma": 2.0,
                # ✅ Hard Mining 설정
                "hard_mining_threshold": CFG.hard_mining_threshold,  # 0.8 (골든 라인)
                "hard_mining_weight": CFG.hard_mining_weight,  # 10.0
            }
        )
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        use_wandb = True
    except Exception as e:
        print(f"Warning: wandb initialization failed: {e}")
        print("Continuing without wandb logging...")
        use_wandb = False

    My_suction_model.apply(inplace_relu)
    optimizer = optim.AdamW(My_suction_model.parameters(), lr=CFG.lr, weight_decay=CFG.wd)

    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.7)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.t_max, eta_min=CFG.min_lr)

    count = 0
    for e in range(max_epoch):
        My_suction_model.train()
# 에폭별 통계 저장용 리스트
        epoch_total_loss = []
        epoch_score_loss = []
        epoch_collision_loss = []  # ✅ Collision Loss 추가
        epoch_score_ap_20   = []  # AP 저장용 리스트
        epoch_score_ap_40   = []
        epoch_score_ap_60   = []
        epoch_score_ap_80   = []
        k = 50

        for i, (batch) in enumerate(train_data_loader):
            
            batch = to_device(batch, device)
            iter_range = e*len(train_data_loader) + i
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
            
            # ✅ Gradient Accumulation: 첫 번째 iteration에서만 zero_grad
            if i % accumulation_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            
            inputs = batch

            # 라벨 GPU 이동 및 차원 맞추기
            seal_label_score = label['seal_score'].float().to(device)         # (B, N)
            wrench_label_score = label['wrench_score'].float().to(device)
            
            # ✅ Collision 라벨 로드
            collision_label = label.get('collision', torch.zeros_like(seal_label_score)).float().to(device)  # (B, N)
            
            # ✅ 1단계: 최종 점수 계산 시 collision 적용
            # 최종 점수 = (seal × wrench) × (1 - collision)
            label_score = (seal_label_score * wrench_label_score) * (1 - collision_label)  # (B, N) - 0~1 사이 값
            
            # 모델 출력: Score와 Collision Logit [cite: 19]
            # Regression 사용: 출력은 이미 Sigmoid를 거쳐 [0, 1] 범위
            pred_score, pred_collision_logit = My_suction_model(inputs, pick_feature) # (B, N_picks, 1), (B, N_picks, 1)
            
            # ✅ 4단계: Hard Mining - 고득점 충돌 지점 마스크 생성
            # 원래 점수(충돌 보정 전)를 사용하여 고득점 충돌 지점 식별
            original_score = seal_label_score * wrench_label_score  # 충돌 보정 전 점수
            hard_mining_mask = (original_score >= CFG.hard_mining_threshold) & (collision_label > 0.5)  # (B, N)
            
            # ✅ 4단계: Hard Mining 가중치 적용
            score_weights = torch.where(hard_mining_mask, 
                                       torch.ones_like(label_score) * CFG.hard_mining_weight,
                                       torch.ones_like(label_score))
            
            # Loss 계산: Regression - SuctionNet의 정교한 점수 활용
            score_diff = (pred_score.squeeze(-1) - label_score) ** 2
            loss_score = (score_diff * score_weights).mean()
            
            # ✅ 3단계: Collision Loss (Focal Loss)
            loss_collision = focal_loss_collision(pred_collision_logit, collision_label)

            # ✅ 3단계: Multi-task Loss
            total_loss = loss_score + CFG.collision_loss_weight * loss_collision
            
            # ✅ Gradient Accumulation: loss를 accumulation_steps로 나눠서 평균화
            # 이렇게 하면 여러 mini-batch의 gradient를 누적한 후 업데이트
            total_loss = total_loss / accumulation_steps
            total_loss.backward()

            # (3) Score AP 계산 (Regression: 출력은 이미 [0, 1] 범위)
            pred_score_flat = pred_score.squeeze(-1)  # (B, N)
            topk_scores, topk_indices = torch.topk(pred_score_flat, k=k, dim=1, largest=True, sorted=True)
            topk_labels = torch.gather(label_score, dim=1, index=topk_indices)

            num_success_20 = (topk_labels >= 0.2).float().sum(dim=1) # (B, )
            precision_at_k_20 = (num_success_20 / k).mean().item()

            num_success_40 = (topk_labels >= 0.4).float().sum(dim=1) # (B, )
            precision_at_k_40 = (num_success_40 / k).mean().item()

            num_success_60 = (topk_labels >= 0.6).float().sum(dim=1) # (B, )
            precision_at_k_60 = (num_success_60 / k).mean().item()

            num_success_80 = (topk_labels >= 0.8).float().sum(dim=1) # (B, )
            precision_at_k_80 = (num_success_80 / k).mean().item()

            # ✅ Loss를 원래 크기로 복원하여 기록 (시각화용)
            epoch_total_loss.append(total_loss.item() * accumulation_steps)
            epoch_score_loss.append(loss_score.item())
            epoch_score_ap_20.append(precision_at_k_20)
            epoch_score_ap_40.append(precision_at_k_40)
            epoch_score_ap_60.append(precision_at_k_60)
            epoch_score_ap_80.append(precision_at_k_80)

            # ✅ Gradient Accumulation: accumulation_steps마다 optimizer.step() 실행
            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_data_loader):
                optimizer.step()

            if count % 10 == 0:
                times = time_stamp() # (함수 정의되어 있다고 가정)
                print(f"[{times}] Epoch: {e} | Iter: {iter_range}")
                print(f"  Total Loss: {total_loss.item() * accumulation_steps:.4f}")
                print(f"  - Score Loss: {loss_score.item():.4f}")
                print(f"  - Collision Loss: {loss_collision.item():.4f} (weight={CFG.collision_loss_weight})")
                print(f"  - Hard Mining Points: {hard_mining_mask.sum().item()}")
                print(f"  Current AP 0.2: {precision_at_k_20:.4f}")
                print(f"  Current AP 0.4: {precision_at_k_40:.4f}")
                print(f"  Current AP 0.6: {precision_at_k_60:.4f}")
                print(f"  Current AP 0.8: {precision_at_k_80:.4f}")
                print(f"Epoch {e} | AP 0.2: {np.mean(epoch_score_ap_20):.4f}")
                print(f"Epoch {e} | AP 0.4: {np.mean(epoch_score_ap_40):.4f}")
                print(f"Epoch {e} | AP 0.6: {np.mean(epoch_score_ap_60):.4f}")
                print(f"Epoch {e} | AP 0.8: {np.mean(epoch_score_ap_80):.4f}")
                print("-" * 30)
                            
            count += 1
        
        train_ap_20 = np.mean(epoch_score_ap_20)
        train_ap_40 = np.mean(epoch_score_ap_40)
        train_ap_60 = np.mean(epoch_score_ap_60)
        train_ap_80 = np.mean(epoch_score_ap_80)

        if use_wandb:
            wandb.log({
                "epoch": e,
                "train/total_loss": np.mean(epoch_total_loss),
                "train/score_loss": np.mean(epoch_score_loss),
                "train/collision_loss": np.mean(epoch_collision_loss),  # ✅ Collision Loss 추가
                "train/AP@0.2": train_ap_20,
                "train/AP@0.4": train_ap_40,
                "train/AP@0.6": train_ap_60,
                "train/AP@0.8": train_ap_80,
                "lr": optimizer.param_groups[0]['lr'],
            }, step=e)

        val_epoch_total_loss = []
        val_epoch_score_loss = []
        val_epoch_collision_loss = []  # ✅ Collision Loss 추가
        val_epoch_score_ap_20   = []  # AP 저장용 리스트
        val_epoch_score_ap_40   = []
        val_epoch_score_ap_60   = []
        val_epoch_score_ap_80   = []

        with torch.no_grad():
            My_suction_model.eval()

            for i, (batch) in enumerate(test_data_loader):
                batch = to_device(batch, device)
                val_label = batch.pop("label")
                val_pick_feature = torch.cat([val_label['coord'], val_label['normal']], dim=-1)
                #1,512,6
                val_inputs = batch
                # 라벨 GPU 이동 및 차원 맞추기
                val_seal_label_score = val_label['seal_score'].float().to(device)         # (B, N)
                val_wrench_label_score = val_label['wrench_score'].float().to(device)
                
                # ✅ Collision 라벨 로드
                val_collision_label = val_label.get('collision', torch.zeros_like(val_seal_label_score)).float().to(device)
                
                # ✅ 1단계: 최종 점수 계산 시 collision 적용
                # 최종 점수 = (seal × wrench) × (1 - collision)
                val_label_score = (val_seal_label_score * val_wrench_label_score) * (1 - val_collision_label)  # (B, N) - 0~1 사이 값

                # 모델 출력: Score와 Collision Logit [cite: 19]
                # Regression 사용: 출력은 이미 Sigmoid를 거쳐 [0, 1] 범위
                val_pred_score, val_pred_collision_logit = My_suction_model(val_inputs, val_pick_feature) # (B, N_picks, 1), (B, N_picks, 1)
                
                # ✅ 4단계: Hard Mining (Validation에도 적용)
                # 원래 점수(충돌 보정 전)를 사용하여 고득점 충돌 지점 식별
                val_original_score = val_seal_label_score * val_wrench_label_score  # 충돌 보정 전 점수
                val_hard_mining_mask = (val_original_score >= CFG.hard_mining_threshold) & (val_collision_label > 0.5)
                val_score_weights = torch.where(val_hard_mining_mask,
                                               torch.ones_like(val_label_score) * CFG.hard_mining_weight,
                                               torch.ones_like(val_label_score))
                
                # Loss 계산: Regression - SuctionNet의 정교한 점수 활용
                val_score_diff = (val_pred_score.squeeze(-1) - val_label_score) ** 2
                val_loss_score = (val_score_diff * val_score_weights).mean()
                
                # ✅ 3단계: Collision Loss
                val_loss_collision = focal_loss_collision(val_pred_collision_logit, val_collision_label)

                val_total_loss = val_loss_score + CFG.collision_loss_weight * val_loss_collision


                # (3) Score AP 계산 (Regression: 출력은 이미 [0, 1] 범위)
                val_pred_score_flat = val_pred_score.squeeze(-1)  # (B, N)
                val_topk_scores, val_topk_indices = torch.topk(val_pred_score_flat, k=k, dim=1, largest=True, sorted=True)
                val_topk_labels = torch.gather(val_label_score, dim=1, index=val_topk_indices)

                val_num_success_20 = (val_topk_labels >= 0.2).float().sum(dim=1) # (B, )
                val_precision_at_k_20 = (val_num_success_20 / k).mean().item()

                val_num_success_40 = (val_topk_labels >= 0.4).float().sum(dim=1) # (B, )
                val_precision_at_k_40 = (val_num_success_40 / k).mean().item()

                val_num_success_60 = (val_topk_labels >= 0.6).float().sum(dim=1) # (B, )
                val_precision_at_k_60 = (val_num_success_60 / k).mean().item()

                val_num_success_80 = (val_topk_labels >= 0.8).float().sum(dim=1) # (B, )
                val_precision_at_k_80 = (val_num_success_80 / k).mean().item()

                val_epoch_score_ap_20.append(val_precision_at_k_20)
                val_epoch_score_ap_40.append(val_precision_at_k_40)
                val_epoch_score_ap_60.append(val_precision_at_k_60)
                val_epoch_score_ap_80.append(val_precision_at_k_80)

                val_epoch_total_loss.append(val_total_loss.item())
                val_epoch_score_loss.append(val_loss_score.item())
                val_epoch_collision_loss.append(val_loss_collision.item())

            mean_val_loss = np.mean(val_epoch_total_loss)
            val_ap_20 = np.mean(val_epoch_score_ap_20)
            val_ap_40 = np.mean(val_epoch_score_ap_40)
            val_ap_60 = np.mean(val_epoch_score_ap_60)
            val_ap_80 = np.mean(val_epoch_score_ap_80)

            if use_wandb:
                wandb.log({
                    "val/loss": mean_val_loss,
                    "val/score_loss": np.mean(val_epoch_score_loss),
                    "val/AP@0.2": val_ap_20,
                    "val/AP@0.4": val_ap_40,
                    "val/AP@0.6": val_ap_60,
                    "val/AP@0.8": val_ap_80,
                    "epoch": e,
                }, step=e)

            times = time_stamp()
            print(f"[{times}] Validation Epoch: {e}")
            print(f"  Val Loss: {mean_val_loss:.4f}")
            print(f"  - Score Loss: {np.mean(val_epoch_score_loss):.4f}")
            print(f"  - Collision Loss: {np.mean(val_epoch_collision_loss):.4f}")
            print(f"  AP@0.2: {val_ap_20:.4f}")
            print(f"  AP@0.4: {val_ap_40:.4f}")
            print(f"  AP@0.6: {val_ap_60:.4f}")
            print(f"  AP@0.8: {val_ap_80:.4f}")
            print("*" * 60)
        
        checkpoint = {
            'epoch': e,
            'model_state_dict': My_suction_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': mean_val_loss,
            'config': {
                'collision_loss_weight': CFG.collision_loss_weight,
                'focal_alpha': 0.75,
                'hard_mining_threshold': CFG.hard_mining_threshold,
                'hard_mining_weight': CFG.hard_mining_weight,
            }
        }

        # 1. 최신 모델 저장 (언제든 이어 학습할 수 있도록)
        latest_path = os.path.join(CFG.save_dir, "latest_model_collision_improved.pth")
        torch.save(checkpoint, latest_path)

        # 2. 베스트 모델 저장 (Validation Loss 기준 최소값 갱신 시)
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_path = os.path.join(CFG.save_dir, "best_model_collision_improved.pth")
            torch.save(checkpoint, best_path)
            print(f"⭐ Best Model Saved! Loss: {best_val_loss:.4f} (Epoch {e})")
        
        scheduler.step()

    if use_wandb:
        wandb.finish()
    save_dir = os.path.join(os.getcwd(), "results")
    os.makedirs(save_dir, exist_ok=True)

    
if __name__ == "__main__":
    train_loop()

