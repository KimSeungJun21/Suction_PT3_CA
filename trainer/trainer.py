import os,sys
import random
import torch
import numpy as np
import wandb  # ✅ wandb 추가
from pathlib import Path
current_file_path = Path(__file__).resolve()
path = Path(current_file_path)
os.environ.pop("BOOST_ROOT", None)

# 프로젝트 루트 경로 설정
work_path = str(path.parent.parent)  # trainer/ -> Suction_PT3_CA-evidence/

sys.path.insert(0, "/home/robot/Downloads/Suction_PT3_CA-evidence_seung/Pointcept-main")
sys.path.insert(0, "/home/robot/Downloads/Suction_PT3_CA-evidence_seung/Suction_PT3_CA-evidence")

from model_utils.loss_utils import FocalLoss, AleatoricLoss, EvidentialRegressionLoss, CollisionAware_EvidentialLoss # Weighted_MT_EvidentialLoss,
# from model_utils.loss_utils import EvidentialRegressionLoss, FocalLoss, AleatoricLoss
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn
from models.PT3_model import PointTransformerV3
from models.My_model import PTCrossATT
from functools import partial

from torch.utils.data import random_split,DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import json
from sklearn.metrics import roc_auc_score, average_precision_score
import numpy as np

from pointcept.datasets import build_dataset, point_collate_fn, collate_fn
device = torch.device("cuda:0")
import time

import logging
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
    # 데이터셋 경로 설정 (환경 변수 우선, 없으면 기본값 사용)
    data_dir: str = os.environ.get("SUCTIONNET_DATA_DIR", '/media/robot/72B2379FB23766AF/suctionnet/dataset')
    label_key: str = "label"
    val_ratio: float = 0.2
    batch_size: int = 8
    hidden: int = 64
    epochs: int = 30
    lr: float = 1e-4 # 1e-3
    seed: int = 22
    save_dir: str = "./runs_PT_more_point_lr_col"
    pos_weight: float = 1.0
    wd: float = 1e-2 # 1e-2
    # ✅ wandb 설정 추가
    wandb_project: str = "cmes-PT"
    wandb_entity: str = None  # None이면 기본 사용자
    wandb_name: str = "cmes-PT-experiment"
# ---- Early Stopping ----
    patience: int = 50        # 개선 없음을 몇 epoch까지 허용할지
    min_delta_loss: float = 1e-4   # '개선'으로 인정할 최소 향상(accuracy 기준)
    stop_on_big_drop: bool = False  # 큰 폭 하락 시 즉시 중단할지
    drop_delta: float = 0.05        # 큰 폭 하락 정의(예: 5%p 하락)
    min_lr: float = 1e-6     # 최소 학습률, # 1e-5
    t_max: int = 30
    # Evidence Regularizer 애니링 설정
    # coeff_start: float = 0.0      # 초기 coeff 값 (0에서 시작)
    # coeff_end: float = 2e-2       # 최종 coeff 값
    # coeff_warmup_epochs: int = 10 # 몇 epoch에 걸쳐 coeff를 증가시킬지
    
    # Collision-aware Loss 설정
    use_collision: bool = True              # Collision 정보 사용 여부
    use_collision_head: bool = True          # Collision Head 사용 여부 (별도 분류 헤드)
    collision_weight_start: float = 0.5     # 초기 collision loss 가중치 (별도 헤드 사용 시 더 높게)
    collision_weight_end: float = 2.0       # 최종 collision loss 가중치 (안전성 우선: 0.4~0.8 구간의 충돌 지점 방어)
    collision_warmup_epochs: int = 10        # 몇 epoch에 걸쳐 가중치를 증가시킬지
    focal_alpha: float = 0.35               # Focal Loss alpha 파라미터 (비충돌:충돌=2:1 비율 고려)
    focal_gamma: float = 2.0                # Focal Loss gamma 파라미터
    
    # High-Score Weighting 설정
    high_score_weight: float = 10.0         # 고득점(0.8+) 지점의 가중치 (전체의 1% 미만이므로 강하게 학습)
    high_score_threshold: float = 0.8       # 고득점 기준

CFG = Config()

# ====== 유틸 ======
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def move_to_device(d, device):
    for k, v in list(d.items()):
        if torch.is_tensor(v):
            d[k] = v.to(device, non_blocking=True)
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
# def accuracy_from_logits(logits, y):
#     probs = torch.sigmoid(logits)
#     preds = (probs > 0.5).long()
#     return (preds == y).float().mean().item()

def accuracy_from_logits(logits, y):
    # logits: (B, 2), y: (B,)
    preds = torch.argmax(logits, dim=1)
    return (preds == y).float().mean().item()

def accuracy_from_prob(p, y):
    preds = (p > 0.5).long()
    return (preds == y).float().mean().item()


def train_loop(log):
    logger = log
    # Config에서 데이터 경로 가져오기
    data_path = CFG.data_dir
    batch_size = CFG.batch_size
    max_iter = 64000
    lr = 0.001
    max_epoch = CFG.epochs
    label_threshold = 0.4
    best_val_loss = float('inf')  # 최소 Loss 추적용 (무한대로 초기화)

    train_data=PT_dataset(data_path,camera='realsense', use_color=False,log = logger)
    valid_data=PT_dataset(data_path,split='test_seen',camera='realsense', use_color=False,log=logger)
    train_data_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            num_workers=6,
            collate_fn=unified_collate_fn,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            prefetch_factor=1,
        )
    
    test_data_loader = torch.utils.data.DataLoader(
            valid_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=6,
            collate_fn=unified_collate_fn,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            prefetch_factor=1,
        )

    My_suction_model = PTCrossATT()

    #PT_model = PointTransformerV3()
    My_suction_model.to(device)
    #aleatoric_criterion = AleatoricLoss(is_log_sigma=False, res_loss='l1', nb_samples=10)

    # ✅ Collision Head 사용 시 Focal Loss 초기화
    if CFG.use_collision and CFG.use_collision_head:
        coll_criterion = FocalLoss(alpha=CFG.focal_alpha, gamma=CFG.focal_gamma, logits=True, reduce=True)
    else:
        coll_criterion = None

    #evidence_loss = #coeff=1e-2

    set_seed(CFG.seed)
    os.makedirs(CFG.save_dir, exist_ok=True)
    # ✅ wandb 초기화
    wandb.init(
        project=CFG.wandb_project,
        entity=CFG.wandb_entity,
        name=CFG.wandb_name,
        config={
            "data_dir": CFG.data_dir,
            "batch_size": CFG.batch_size,
            "epochs": CFG.epochs,
            "learning_rate": CFG.lr,
            "weight_decay": CFG.wd,
            "pos_weight": CFG.pos_weight,
            "patience": CFG.patience,
            "val_ratio": CFG.val_ratio,
            "seed": CFG.seed
        }
    )
    wandb.define_metric("epoch")                      # epoch을 축으로
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("val/*",   step_metric="epoch")

    My_suction_model.apply(inplace_relu)
    optimizer = optim.AdamW(My_suction_model.parameters(), lr=CFG.lr, weight_decay=CFG.wd)

    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.7)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.t_max, eta_min=CFG.min_lr)

    # Evidence Regularizer 애니링 계수 계산 함수
    # def get_coeff(epoch, start=CFG.coeff_start, end=CFG.coeff_end, warmup_epochs=CFG.coeff_warmup_epochs):
    #     """
    #     에포크에 따라 coeff를 점진적으로 증가시키는 함수
    #     0에서 시작하여 warmup_epochs 동안 end 값까지 선형적으로 증가
    #     """
    #     if warmup_epochs == 0:
    #         return end
    #     if epoch < warmup_epochs:
    #         # 선형 애니링: start에서 end로 증가
    #         return start + (end - start) * (epoch / warmup_epochs)
    #     else:
    #         return end
    
    # Collision Loss 가중치 Warm-up 함수
    def get_collision_weight(epoch, start=CFG.collision_weight_start, 
                            end=CFG.collision_weight_end, 
                            warmup_epochs=CFG.collision_warmup_epochs):
        """
        에포크에 따라 collision loss 가중치를 점진적으로 증가시키는 함수
        초기에는 약하게 시작하여 warmup_epochs 동안 end 값까지 선형적으로 증가
        이렇게 하면 Evidence 모델이 먼저 학습된 후 Collision 정보가 점진적으로 반영됨
        """
        if warmup_epochs == 0:
            return end
        if epoch < warmup_epochs:
            # 선형 애니링: start에서 end로 증가
            return start + (end - start) * (epoch / warmup_epochs)
        else:
            return end
    
    count =0
    global_step = 0
    for e in range(max_epoch):
        My_suction_model.train()
        # 에폭별 통계 저장용 리스트
        epoch_total_loss = []
        epoch_score_loss = []
        epoch_coll_loss  = []
        epoch_coll_acc   = []
        epoch_evidence_loss = []  # Evidence loss 별도 추적
        epoch_collision_loss = []  # Collision loss 별도 추적
        epoch_score_auc = []
        epoch_score_ap_20   = []  # [추가] AP 저장용 리스트
        epoch_score_ap_40   = []
        epoch_score_ap_60   = []
        epoch_score_ap_80   = []
        k = 50
        epoch_aleatoric_uncertainty = []
        epoch_epistemic_uncertainty = []

        for i, (batch) in enumerate(train_data_loader):
            
            batch = to_device(batch, device)
            iter_range = e*len(train_data_loader) + i
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
            
            # 입력 텐서 전부 같은 디바이스로    
            optimizer.zero_grad(set_to_none=True)
            inputs = batch

            # 라벨 GPU 이동 및 차원 맞추기
            seal_label_score = label['seal_score'].float().cuda()         # (B, N)
            wrench_label_score = label['wrench_score'].float().cuda()
            label_score = seal_label_score * wrench_label_score
            
            # ✅ Collision 정보 로드 및 처리
            if CFG.use_collision and 'collision' in label:
                label_collision = label['collision'].float().cuda()  # (B, N)
            else:
                # Collision 정보가 없으면 모두 정상(0)으로 설정
                label_collision = torch.zeros_like(label_score)
            
            # ✅ 모델 출력 받기 (Collision Head 사용 시 튜플 반환)
            if CFG.use_collision and CFG.use_collision_head:
                evidential_output, collision_logit = My_suction_model(inputs, pick_feature)
                # evidential_output: (B, N, 4) - [gamma, v, alpha, beta]
                # collision_logit: (B, N, 1) - 충돌 logit
            else:
                evidential_output = My_suction_model(inputs, pick_feature)
                collision_logit = None
            
            # Evidence Regularizer 애니링: epoch에 따라 coeff를 점진적으로 증가
            # current_coeff = get_coeff(e)
            current_coeff = 1e-2
            
            # ✅ Loss 계산
            if CFG.use_collision and CFG.use_collision_head:
                # 방법 1: Collision Head 사용 (별도 이진 분류)
                # 1-1. Evidential Loss (정상 지점에만 집중하도록 가중치 조절)
                # 충돌이 아닌 지점의 점수만 정확하게 맞추도록 유도
                normal_mask = 1.0 - label_collision
                # 정상 지점에 더 큰 가중치를 주어 학습
                weighted_label_score = label_score * normal_mask
                # ✅ 고득점 가중치 적용 (고득점 데이터는 전체의 1% 미만이므로 강하게 학습)
                loss_evidence = EvidentialRegressionLoss(
                    weighted_label_score, evidential_output, 
                    coeff=current_coeff,
                    high_score_weight=CFG.high_score_weight,
                    high_score_threshold=CFG.high_score_threshold
                )
                
                # 1-2. Collision Loss (이진 분류, Focal Loss 사용)
                # label_collision: 1(충돌), 0(정상)
                loss_collision = coll_criterion(collision_logit.squeeze(-1), label_collision)
                
                # 1-3. 통합 Loss (충돌 방지는 매우 중요하므로 가중치 조절)
                current_collision_weight = get_collision_weight(e)
                loss_score = loss_evidence + current_collision_weight * loss_collision
                
            elif CFG.use_collision:
                # 방법 2: 기존 Collision-aware Loss 사용 (단일 헤드)
                current_collision_weight = get_collision_weight(e)
                loss_score = CollisionAware_EvidentialLoss(
                    label_score, evidential_output, label_collision,
                    coeff=current_coeff, 
                    collision_weight=current_collision_weight
                )
            else:
                # 방법 3: Collision 미사용 시 기존 Loss 사용 (고득점 가중치 적용)
                loss_score = EvidentialRegressionLoss(
                    label_score, evidential_output, 
                    coeff=current_coeff,
                    high_score_weight=CFG.high_score_weight,
                    high_score_threshold=CFG.high_score_threshold
                )
            # loss_score = Weighted_MT_EvidentialLoss(label_score, evidential_output, coeff=current_coeff)
            
            # ✅ 출력 형태에 따라 처리
            if CFG.use_collision and CFG.use_collision_head:
                # Collision Head 사용 시 evidential_output만 사용
                units = evidential_output.shape[-1] // 4
                gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
            else:
                units = evidential_output.shape[-1] // 4
                gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
            # 1. 알레아토리 불확실성 (데이터 노이즈)
            aleatoric = beta / (alpha - 1)

            # 2. 에피스테믹 불확실성 (모델의 확신도 - 지식 부족)
            epistemic = beta / (v * (alpha - 1))
            #loss_score = weighted_mse_loss(pred_score_logit.squeeze(-1), label_score, weight_val=2.0)

            epoch_aleatoric_uncertainty.append(aleatoric.mean().item())
            epoch_epistemic_uncertainty.append(epistemic.mean().item())

            total_loss = (1.0 * loss_score) #+ (1.0 * loss_collision)
            total_loss.backward()

            # ✅ gamma 추출 (evidential_output에서)
            if CFG.use_collision and CFG.use_collision_head:
                gamma = evidential_output[:, :, 0]
            else:
                gamma = evidential_output[:, :, 0]
            topk_scores, topk_indices = torch.topk(gamma, k=k, dim=1, largest=True, sorted=True)
            
            topk_labels = torch.gather(label_score, dim=1, index=topk_indices)

            num_success_20 = (topk_labels >= 0.2).float().sum(dim=1) # (B, )
            precision_at_k_20 = (num_success_20 / k).mean().item()

            num_success_40 = (topk_labels >= 0.4).float().sum(dim=1) # (B, )
            precision_at_k_40 = (num_success_40 / k).mean().item()

            num_success_60 = (topk_labels >= 0.6).float().sum(dim=1) # (B, )
            precision_at_k_60 = (num_success_60 / k).mean().item()

            num_success_80 = (topk_labels >= 0.8).float().sum(dim=1) # (B, )
            precision_at_k_80 = (num_success_80 / k).mean().item()

            epoch_total_loss.append(total_loss.item())
            epoch_score_loss.append(loss_score.item())
            
            # ✅ Collision Head 사용 시 각 Loss 별도 추적
            if CFG.use_collision and CFG.use_collision_head:
                epoch_evidence_loss.append(loss_evidence.item())
                epoch_collision_loss.append(loss_collision.item())
            # epoch_coll_loss.append(loss_collision.item())
            # epoch_coll_acc.append(acc_coll)
            #epoch_score_auc.append(auc_score) # 리스트 선언 필요
            epoch_score_ap_20.append(precision_at_k_20)    # [추가] 리스트에 추가
            epoch_score_ap_40.append(precision_at_k_40)
            epoch_score_ap_60.append(precision_at_k_60)
            epoch_score_ap_80.append(precision_at_k_80)

            #loss.backward()
            optimizer.step()
            stt = (e+1) * len(train_data_loader)

            if count % 100 == 0:
                times = time_stamp() # (함수 정의되어 있다고 가정)
                print(f"[{times}] Epoch: {e} | Iter: {iter_range}")
                print(f"  Total Loss: {total_loss.item():.4f}")
                print(f"  - Score Loss: {loss_score.item():.4f}")
                print(f"  - Coeff (Evidence Reg): {current_coeff:.6f}")  # 현재 coeff 표시
                if CFG.use_collision:
                    current_collision_weight = get_collision_weight(e)
                    collision_ratio = label_collision.mean().item()
                    high_score_ratio = (label_score >= CFG.high_score_threshold).float().mean().item()
                    print(f"  - Collision Weight: {current_collision_weight:.4f}")
                    print(f"  - Collision Ratio: {collision_ratio:.4f}")
                    print(f"  - High Score (>= {CFG.high_score_threshold}) Ratio: {high_score_ratio:.4f}")
                    if CFG.use_collision_head:
                        print(f"  - Evidence Loss: {loss_evidence.item():.4f}")
                        print(f"  - Collision Loss: {loss_collision.item():.4f}")
                print(f"  Current AP 0.2: {precision_at_k_20:.4f}")
                print(f"  Current AP 0.4: {precision_at_k_40:.4f}")
                print(f"  Current AP 0.6: {precision_at_k_60:.4f}")
                print(f"  Current AP 0.8: {precision_at_k_80:.4f}")
                print(f"  Uncertainty (Current Batch):")
                print(f"    - Aleatoric (Data Noise): {aleatoric.mean().item():.4f}")
                print(f"    - Epistemic (Model Conf): {epistemic.mean().item():.4f}")

                print(f"Epoch {e+1} | AP 0.2: {np.mean(epoch_score_ap_20):.4f}")
                print(f"Epoch {e+1} | AP 0.4: {np.mean(epoch_score_ap_40):.4f}")
                print(f"Epoch {e+1} | AP 0.6: {np.mean(epoch_score_ap_60):.4f}")
                print(f"Epoch {e+1} | AP 0.8: {np.mean(epoch_score_ap_80):.4f}")
                # [추가] 이번 에폭 전체의 평균 불확실성
                print(f"  Epoch {e+1} Avg Uncertainty:")
                print(f"    - Avg Aleatoric: {np.mean(epoch_aleatoric_uncertainty):.4f}")
                print(f"    - Avg Epistemic: {np.mean(epoch_epistemic_uncertainty):.4f}")

                print("-" * 30)
                            
            count+=1
            global_step = 0
        
        train_ap_20 = np.mean(epoch_score_ap_20)
        train_ap_40 = np.mean(epoch_score_ap_40)
        train_ap_60 = np.mean(epoch_score_ap_60)
        train_ap_80 = np.mean(epoch_score_ap_80)

        log_dict = {
            "epoch": e,
            "train/total_loss": np.mean(epoch_total_loss),
            "train/score_loss": np.mean(epoch_score_loss),
            "train/AP@0.2": train_ap_20,
            "train/AP@0.4": train_ap_40,
            "train/AP@0.6": train_ap_60,
            "train/AP@0.8": train_ap_80,
            "lr": optimizer.param_groups[0]['lr'],
            "coeff": current_coeff,  # Evidence Regularizer 계수 로깅
        }
        if CFG.use_collision:
            log_dict["collision_weight"] = get_collision_weight(e)
            if CFG.use_collision_head and len(epoch_evidence_loss) > 0:
                log_dict["train/evidence_loss"] = np.mean(epoch_evidence_loss)
                log_dict["train/collision_loss"] = np.mean(epoch_collision_loss)
        wandb.log(log_dict, step=e)

        val_correct = 0
        val_epoch_total_loss = []
        val_epoch_score_loss = []
        val_epoch_coll_loss  = []
        val_epoch_evidence_loss = []  # Validation Evidence loss 별도 추적
        val_epoch_collision_loss = []  # Validation Collision loss 별도 추적

        val_epoch_score_ap_20   = []  # [추가] AP 저장용 리스트
        val_epoch_score_ap_40   = []
        val_epoch_score_ap_60   = []
        val_epoch_score_ap_80   = []
        val_epoch_aleatoric_uncertainty = []
        val_epoch_epistemic_uncertainty = []
        with torch.no_grad():
            My_suction_model.eval()

            for i, (batch) in enumerate(test_data_loader):
                batch = to_device(batch, device)
                val_label = batch.pop("label")
                val_pick_feature = torch.cat([val_label['coord'], val_label['normal']], dim=-1)
                #1,512,6
                val_inputs = batch
                # 라벨 GPU 이동 및 차원 맞추기
                val_seal_label_score = val_label['seal_score'].float().cuda()         # (B, N)
                val_wrench_label_score = val_label['wrench_score'].float().cuda()
                val_label_score = val_seal_label_score * val_wrench_label_score
                
                # ✅ Validation에서도 Collision 정보 사용
                if CFG.use_collision and 'collision' in val_label:
                    val_label_collision = val_label['collision'].float().cuda()  # (B, N)
                else:
                    val_label_collision = torch.zeros_like(val_label_score)

                # ✅ Validation 모델 출력 받기
                if CFG.use_collision and CFG.use_collision_head:
                    val_evidential_output, val_collision_logit = My_suction_model(val_inputs, val_pick_feature)
                else:
                    val_evidential_output = My_suction_model(val_inputs, val_pick_feature)
                    val_collision_logit = None
                
                # Validation에서도 동일한 coeff 사용 (현재 epoch의 coeff)
                # val_current_coeff = get_coeff(e)
                val_current_coeff = 1e-2
                
                # ✅ Validation Loss 계산
                if CFG.use_collision and CFG.use_collision_head:
                    # Collision Head 사용 시
                    val_normal_mask = 1.0 - val_label_collision
                    val_weighted_label_score = val_label_score * val_normal_mask
                    # ✅ Validation에서도 고득점 가중치 적용
                    val_loss_evidence = EvidentialRegressionLoss(
                        val_weighted_label_score, val_evidential_output, 
                        coeff=val_current_coeff,
                        high_score_weight=CFG.high_score_weight,
                        high_score_threshold=CFG.high_score_threshold
                    )
                    val_loss_collision = coll_criterion(val_collision_logit.squeeze(-1), val_label_collision)
                    
                    val_current_collision_weight = get_collision_weight(e)
                    val_loss_score = val_loss_evidence + val_current_collision_weight * val_loss_collision
                    
                    val_epoch_evidence_loss.append(val_loss_evidence.item())
                    val_epoch_collision_loss.append(val_loss_collision.item())
                elif CFG.use_collision:
                    # 기존 Collision-aware Loss 사용
                    val_current_collision_weight = get_collision_weight(e)
                    val_loss_score = CollisionAware_EvidentialLoss(
                        val_label_score, val_evidential_output, val_label_collision,
                        coeff=val_current_coeff,
                        collision_weight=val_current_collision_weight
                    )
                else:
                    # ✅ Validation에서도 고득점 가중치 적용
                    val_loss_score = EvidentialRegressionLoss(
                        val_label_score, val_evidential_output, 
                        coeff=val_current_coeff,
                        high_score_weight=CFG.high_score_weight,
                        high_score_threshold=CFG.high_score_threshold
                    )

                # ✅ Validation 출력 형태에 따라 처리
                if CFG.use_collision and CFG.use_collision_head:
                    val_units = val_evidential_output.shape[-1] // 4
                    val_gamma, val_v, val_alpha, val_beta = torch.split(val_evidential_output, val_units, dim=-1)
                else:
                    val_units = val_evidential_output.shape[-1] // 4
                    val_gamma, val_v, val_alpha, val_beta = torch.split(val_evidential_output, val_units, dim=-1)
                # 1. 알레아토리 불확실성 (데이터 노이즈)
                val_aleatoric = val_beta / (val_alpha - 1)
                # 2. 에피스테믹 불확실성 (모델의 확신도 - 지식 부족)
                val_epistemic = val_beta / (val_v * (val_alpha - 1))
                #loss_score = weighted_mse_loss(pred_score_logit.squeeze(-1), label_score, weight_val=2.0)

                val_epoch_aleatoric_uncertainty.append(val_aleatoric.mean().item())
                val_epoch_epistemic_uncertainty.append(val_epistemic.mean().item())


                val_total_loss = (1.0 * val_loss_score) #+ (1.0 * val_loss_collision)

                # ✅ Validation gamma 추출
                if CFG.use_collision and CFG.use_collision_head:
                    val_gamma = val_evidential_output[:, :, 0]
                else:
                    val_gamma = val_evidential_output[:, :, 0]

                val_topk_scores, val_topk_indices = torch.topk(val_gamma, k=k, dim=1, largest=True, sorted=True)
                val_topk_indices = val_topk_indices.squeeze(-1)
                val_topk_labels = torch.gather(val_label_score, dim=1, index=val_topk_indices)

                val_num_success_20 = (val_topk_labels >= 0.2).float().sum(dim=1) # (B, )
                val_precision_at_k_20 = (val_num_success_20 / k).mean().item()

                val_num_success_40 = (val_topk_labels >= 0.4).float().sum(dim=1) # (B, )
                val_precision_at_k_40 = (val_num_success_40 / k).mean().item()

                val_num_success_60 = (val_topk_labels >= 0.6).float().sum(dim=1) # (B, )
                val_precision_at_k_60 = (val_num_success_60 / k).mean().item()

                val_num_success_80 = (val_topk_labels >= 0.8).float().sum(dim=1) # (B, )
                val_precision_at_k_80 = (val_num_success_80 / k).mean().item()

                # epoch_coll_acc.append(acc_coll)
                #epoch_score_auc.append(auc_score) # 리스트 선언 필요
                val_epoch_score_ap_20.append(val_precision_at_k_20)    # [추가] 리스트에 추가
                val_epoch_score_ap_40.append(val_precision_at_k_40)
                val_epoch_score_ap_60.append(val_precision_at_k_60)
                val_epoch_score_ap_80.append(val_precision_at_k_80)


                # 5. 리스트에 저장
                val_epoch_total_loss.append(val_total_loss.item())
                val_epoch_score_loss.append(val_loss_score.item())

            mean_val_loss = np.mean(val_epoch_total_loss)
            val_ap_20 = np.mean(val_epoch_score_ap_20)
            val_ap_40 = np.mean(val_epoch_score_ap_40)
            val_ap_60 = np.mean(val_epoch_score_ap_60)
            val_ap_80 = np.mean(val_epoch_score_ap_80)

            val_log_dict = {
                "val/loss": mean_val_loss,
                "val/score_loss": np.mean(val_epoch_score_loss),
                "val/AP@0.2": val_ap_20,
                "val/AP@0.4": val_ap_40,
                "val/AP@0.6": val_ap_60,
                "val/AP@0.8": val_ap_80,
                "epoch": e,
            }
            if CFG.use_collision:
                val_log_dict["val/collision_weight"] = get_collision_weight(e)
                if CFG.use_collision_head and len(val_epoch_evidence_loss) > 0:
                    val_log_dict["val/evidence_loss"] = np.mean(val_epoch_evidence_loss)
                    val_log_dict["val/collision_loss"] = np.mean(val_epoch_collision_loss)
            wandb.log(val_log_dict, step=e)

            times = time_stamp()
            print(f"[{times}] Validation Epoch: {e}")
            print(f"  Total val Loss: {np.mean(val_epoch_score_loss)}")
            print(f"  AP@0.2: {val_ap_20:.4f}")
            print(f"  AP@0.4: {val_ap_40:.4f}")
            print(f"  AP@0.6: {val_ap_60:.4f}")
            print(f"  AP@0.8: {val_ap_80:.4f}")
            print(f"  Epoch {e+1} Avg Uncertainty:")
            print(f"    - Avg Aleatoric: {np.mean(val_epoch_aleatoric_uncertainty):.4f}")
            print(f"    - Avg Epistemic: {np.mean(val_epoch_epistemic_uncertainty):.4f}")
            print("*" * 60)
        
        checkpoint = {
            'epoch': e,
            'model_state_dict': My_suction_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': mean_val_loss,
        }

        # 1. 최신 모델 저장 (언제든 이어 학습할 수 있도록)
        latest_path = os.path.join(CFG.save_dir, "latest_model.pth")
        torch.save(checkpoint, latest_path)

        # 2. 베스트 모델 저장 (Validation Loss 기준 최소값 갱신 시)
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_path = os.path.join(CFG.save_dir, "best_model_loss.pth")
            torch.save(checkpoint, best_path)
            print(f"⭐ Best Model Saved! Loss: {best_val_loss:.4f} (Epoch {e})")
        
        
        #torch.save(PT_model.state_dict(), "save_point_net_"+str(e)+".pth")
        scheduler.step()

    wandb.finish()
    save_dir = os.path.join(os.getcwd(), "results")
    os.makedirs(save_dir, exist_ok=True)

    
if __name__ == "__main__":
    log_file_path = os.path.join(work_path,'log')

    log_filename = os.path.join(log_file_path,f"planning.log")
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_filename, mode='w'),
            #logging.StreamHandler()
        ]
    )
    logging.getLogger().handlers[0].flush()
    logging.info("✅ 로그가 정상적으로 기록됩니다.")
    train_loop(log = logging)
