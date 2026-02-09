"""
Collision-aware Inference with Uncertainty Calibration

이 코드는 다음 기능을 제공합니다:
1. 멀티태스크 모델 출력 처리 (evidential_output, collision_logit)
2. 불확실성 계산 및 정규화 (aleatoric + epistemic)
3. 충돌 확률 기반 점수 보정
4. 최종 Calibration Score 계산
5. 정규화 기준값(u_min, u_max) 확보 및 저장
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import scipy.io as scio
import time
import pickle
import json
from pathlib import Path
from tqdm import tqdm
from collections.abc import Mapping, Sequence

current_file_path = Path(__file__).resolve()
path = Path(current_file_path)
work_path = str(path.parent.parent)
sys.path.insert(0, work_path)

# Add paths for MPT model
os.environ.pop("BOOST_ROOT", None)

# Pointcept 라이브러리 경로 설정
pointcept_path = os.environ.get('POINTCEPT_PATH', None)
if pointcept_path is None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pointcept_path = os.path.join(os.path.dirname(base_dir), 'Pointcept-main')
    if not os.path.exists(pointcept_path):
        pointcept_path = "/home/kimseungjun/task/PointTransformer/Pointcept"

if os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
    print(f"Pointcept path: {pointcept_path}")
else:
    print(f"Warning: Pointcept path not found: {pointcept_path}")

from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn
from model_utils.loader_utils import (
    CenterShift, NormalizeColor, ToTensor, Collect, GridSample, SphereCrop,
    CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask
)

import random
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(0)

minimum_num_pt = 50
num_pt = 1024
width = 1280
height = 720
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
default_path = os.path.join(BASE_DIR, 'trainer', 'runs_PT_more_point_lr', 'best_model_loss.pth')

parser = argparse.ArgumentParser()
parser.add_argument('--split', default='test_seen', help='dataset split [default: test_seen]')
parser.add_argument('--camera', default='realsense', help='camera to use [default: realsense]')
parser.add_argument('--dump_dir', default='mpt_collision_aware', help='where to save')
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default=default_path, help='path to checkpoint')
parser.add_argument('--dataset_root', default='/media/robot/72B2379FB23766AF/suctionnet/dataset', help='where dataset is')
parser.add_argument('--uncertainty_config', default=None, help='path to uncertainty normalization config (u_min, u_max)')
parser.add_argument('--compute_uncertainty_stats', action='store_true', help='compute and save uncertainty statistics')
parser.add_argument('--lambda', type=float, default=1.0, dest='lam', help='lambda value for aleatoric uncertainty weighting (default: 1.0)')
parser.add_argument('--u_max_safety_margin', type=float, default=1.0, help='safety margin multiplier for u_max (default: 1.0, increase to allow more points above u_max)')
cfgs = parser.parse_args()
print(cfgs)

device = torch.device("cuda:{}".format(cfgs.gpu_id) if torch.cuda.is_available() else "cpu")
split = cfgs.split
camera = cfgs.camera
dataset_root = cfgs.dataset_root
checkpoint_path = cfgs.checkpoint_path
uncertainty_config_path = cfgs.uncertainty_config

dump_dir = os.path.join('experiment', cfgs.dump_dir)
torch.cuda.set_device(device)

# Load model
print(f"Loading model from {checkpoint_path}")
net = PTCrossATT(hidden_dim=512, nhead=4)
net.to(device)

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        net.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        net.load_state_dict(checkpoint['state_dict'])
    else:
        net.load_state_dict(checkpoint)
    print("Model loaded successfully")
else:
    raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

net.eval()

# Load uncertainty normalization values
u_min = None
u_max = None
if uncertainty_config_path and os.path.exists(uncertainty_config_path):
    with open(uncertainty_config_path, 'r') as f:
        unc_config = json.load(f)
        u_min = unc_config.get('u_min')
        u_max = unc_config.get('u_max')
        print(f"Loaded uncertainty normalization: u_min={u_min:.6f}, u_max={u_max:.6f}")
    print(f"Using lambda={cfgs.lam:.2f}, u_max_safety_margin={cfgs.u_max_safety_margin:.2f}")
elif not cfgs.compute_uncertainty_stats:
    print("Warning: Uncertainty config not found. Using per-batch normalization (less stable).")
    print("Run with --compute_uncertainty_stats first to generate config file.")


def to_device(data, device):
    """Move nested data structures to device"""
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    elif isinstance(data, Mapping):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
        return [to_device(d, device) for d in data]
    else:
        return data


def chunk_list(lst, chunk_size):
    """Split list into chunks"""
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]


def compute_calibrated_scores(evidential_output, collision_logit, 
                               u_min=None, u_max=None, lam=1.0, 
                               u_max_safety_margin=1.0, eps=1e-8):
    """
    불확실성과 충돌 확률을 고려한 최종 Calibration Score 계산
    
    Args:
        evidential_output: (B, N, 4) - [gamma, v, alpha, beta]
        collision_logit: (B, N, 1) - 충돌 logit
        u_min: 불확실성 정규화 최소값 (전역 고정값)
        u_max: 불확실성 정규화 최대값 (전역 고정값)
        lam: Aleatoric uncertainty 가중치 (기본 1.0, 외부에서 조절 가능)
        u_max_safety_margin: u_max에 곱할 Safety Margin (기본 1.0)
                            - 1.0: 원래 u_max 사용 (가장 보수적, 많은 점수가 0이 될 수 있음)
                            - 1.2: u_max를 20% 더 크게 설정 (더 많은 점수 유지)
                            - 1.5: u_max를 50% 더 크게 설정 (Novel 물체에 유리)
        eps: 수치 안정성
    
    Returns:
        final_scores: (B, N) - 최종 Calibration Score
        u_total: (B, N) - 총 불확실성 (정규화 전)
        u_norm: (B, N) - 정규화된 불확실성
        prob_collision: (B, N) - 충돌 확률
    """
    # [1] 모델 출력 및 분리
    units = evidential_output.shape[-1] // 4
    gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
    
    # [2] 불확실성 계산
    # Aleatoric uncertainty (데이터 노이즈)
    u_ale = beta / (alpha - 1 + eps)
    
    # Epistemic uncertainty (모델의 확신도 - 지식 부족)
    u_epi = beta / (v * (alpha - 1) + eps)
    
    # 총 불확실성 (lam 가중치 적용)
    u_total = u_epi + (lam * u_ale)
    u_total = u_total.squeeze(-1)  # (B, N)
    
    # [3] 불확실성 정규화
    if u_min is not None and u_max is not None:
        # 전역 고정값 사용 (Seen 데이터셋에서 계산된 값)
        # Safety Margin: u_max에 safety_margin을 곱하여 더 여유있게 설정
        # 이렇게 하면 u_max보다 약간 큰 값도 1로 clamp되지 않고 일부 점수를 유지
        u_max_adjusted = u_max * u_max_safety_margin
        u_norm = (u_total - u_min) / (u_max_adjusted - u_min + eps)
    else:
        # 배치별 정규화 (덜 안정적이지만 사용 가능)
        u_min_batch = u_total.min(dim=1, keepdim=True)[0]
        u_max_batch = u_total.max(dim=1, keepdim=True)[0]
        u_max_batch_adjusted = u_max_batch * u_max_safety_margin
        u_norm = (u_total - u_min_batch) / (u_max_batch_adjusted - u_min_batch + eps)
    
    # Safety Margin을 적용했으므로 clamp 범위도 조정
    # u_max_safety_margin > 1.0이면 일부 값이 1.0을 초과할 수 있지만, 
    # 최종 점수 계산 시 (1.0 - u_norm)이 음수가 되지 않도록 clamp
    u_norm = torch.clamp(u_norm, 0.0, 1.0)
    
    # [4] 충돌 확률 계산
    prob_collision = torch.sigmoid(collision_logit).squeeze(-1)  # (B, N)
    
    # [5] 최종 Calibration Score (3중 필터)
    # 이 점수를 기준으로 Top-K를 뽑습니다.
    gamma_squeezed = gamma.squeeze(-1)  # (B, N)
    final_scores = gamma_squeezed * (1.0 - u_norm) * (1.0 - prob_collision)
    
    return final_scores, u_total, u_norm, prob_collision


def compute_uncertainty_statistics(valid_data, split='test_seen', 
                                   num_scenes=None, chunk_size=4):
    """
    Seen Validation 데이터셋에서 불확실성 통계를 계산하여 u_min, u_max 확보
    
    Args:
        valid_data: PT_dataset 인스턴스
        split: 데이터셋 split
        num_scenes: 계산할 scene 개수 (None이면 전체)
        chunk_size: 배치 크기
    
    Returns:
        u_min: 하위 1% 지점의 값
        u_max: 상위 99% 지점의 값
    """
    print("=" * 60)
    print("Computing uncertainty statistics from Seen validation set...")
    print("=" * 60)
    
    all_u_total = []
    
    # Scene 리스트 결정
    if split == 'test_seen':
        scene_list = list(range(100, 130))
    elif split == 'test_similar':
        scene_list = list(range(130, 160))
    elif split == 'test_novel':
        scene_list = list(range(160, 190))
    else:
        scene_list = list(range(100, 130))
    
    if num_scenes is not None:
        scene_list = scene_list[:num_scenes]
    
    print(f"Processing {len(scene_list)} scenes...")
    
    for scene_idx in tqdm(scene_list, desc="Scenes"):
        for anno_idx in tqdm(range(256), desc=f"Scene {scene_idx}", leave=False):
            try:
                samples, pick_suction_points, pick_normal_points = valid_data.test_inference(scene_idx, anno_idx)
                
                for chunk in chunk_list(samples, chunk_size):
                    batch_data = unified_collate_fn(chunk)
                    batch = to_device(batch_data, device)
                    label = batch.pop("label")
                    pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
                    inputs = batch
                    
                    with torch.no_grad():
                        # 멀티태스크 모델 출력
                        evidential_output, collision_logit = net(inputs, pick_feature)
                        
                        # 불확실성 계산
                        units = evidential_output.shape[-1] // 4
                        gamma, v, alpha, beta = torch.split(evidential_output, units, dim=-1)
                        
                        u_ale = beta / (alpha - 1 + 1e-8)
                        u_epi = beta / (v * (alpha - 1) + 1e-8)
                        # 기본적으로 lam=1.0 사용 (통계 계산 시)
                        u_total = (u_epi + 1.0 * u_ale).squeeze(-1)
                        
                        # 모든 포인트의 u_total 값을 수집
                        all_u_total.append(u_total.detach().cpu().numpy().flatten())
                    
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"Error processing scene {scene_idx}, anno {anno_idx}: {e}")
                continue
    
    # 전체 불확실성 값 합치기
    all_u_total = np.concatenate(all_u_total)
    
    # 통계 계산
    u_min = np.percentile(all_u_total, 1.0)   # 하위 1%
    u_max = np.percentile(all_u_total, 99.0)   # 상위 99%
    u_mean = np.mean(all_u_total)
    u_std = np.std(all_u_total)
    
    print("=" * 60)
    print("Uncertainty Statistics:")
    print(f"  Total points: {len(all_u_total):,}")
    print(f"  u_min (1%): {u_min:.6f}")
    print(f"  u_max (99%): {u_max:.6f}")
    print(f"  u_mean: {u_mean:.6f}")
    print(f"  u_std: {u_std:.6f}")
    print("=" * 60)
    
    return u_min, u_max


def inference(scene_idx, valid_data, u_min=None, u_max=None, lam=1.0, u_max_safety_margin=1.0):
    """
    단일 scene에 대한 inference 수행
    
    Args:
        scene_idx: Scene 인덱스
        valid_data: PT_dataset 인스턴스
        u_min: 불확실성 정규화 최소값
        u_max: 불확실성 정규화 최대값
        lam: Aleatoric uncertainty 가중치
        u_max_safety_margin: u_max에 곱할 Safety Margin
    """
    infer_time_list = []
    
    for anno_idx in range(256):
        try:
            samples, pick_suction_points, pick_normal_points = valid_data.test_inference(scene_idx, anno_idx)
            
            chunk_size = 4
            all_scores = []
            
            for chunk in chunk_list(samples, chunk_size):
                batch_data = unified_collate_fn(chunk)
                batch = to_device(batch_data, device)
                label = batch.pop("label")
                pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
                inputs = batch
                
                with torch.no_grad():
                    # [1] 멀티태스크 모델 출력
                    evidential_output, collision_logit = net(inputs, pick_feature)
                    
                    # [2-5] 최종 Calibration Score 계산
                    final_scores, u_total, u_norm, prob_collision = compute_calibrated_scores(
                        evidential_output, collision_logit,
                        u_min=u_min, u_max=u_max, 
                        lam=lam,
                        u_max_safety_margin=u_max_safety_margin
                    )
                    
                    all_scores.append(final_scores.detach().cpu())
                
                torch.cuda.empty_cache()
            
            # 모든 배치의 점수 합치기
            scores = torch.cat(all_scores, dim=0)  # (B_total, N)
            
            # Top-200 추출 (최종 Calibration Score 기준)
            topk_scores, topk_indices = torch.topk(scores, k=200, dim=1, largest=True, sorted=True)
            top_suction_indices = topk_indices.detach().cpu().numpy()
            
            # NumPy 변환
            if torch.is_tensor(pick_normal_points):
                pick_normal_points = pick_normal_points.numpy()
            if torch.is_tensor(pick_suction_points):
                pick_suction_points = pick_suction_points.numpy()
            
            B = scores.shape[0]
            batch_idx = np.arange(B)[:, None]
            
            # 결과 배열 구성: [score, normal(3), point(3)]
            suction_arr = np.concatenate([
                scores[batch_idx, top_suction_indices][..., np.newaxis],      # (B, K, 1)
                pick_normal_points[batch_idx, top_suction_indices],          # (B, K, 3)
                pick_suction_points[batch_idx, top_suction_indices],          # (B, K, 3)
            ], axis=-1)
            
            suction_arr = suction_arr.reshape(-1, 7)
            
            # 저장
            if len(suction_arr) > 0:
                suction_dir = os.path.join(dump_dir, split, 'scene_%04d' % scene_idx, camera, 'suction')
                os.makedirs(suction_dir, exist_ok=True)
                print(f'Saving: {suction_dir}/%04d.npz' % anno_idx)
                np.savez(suction_dir + '/%04d.npz' % anno_idx, suction_arr)
            else:
                print(f"No suctions generated for scene {scene_idx}, annotation {anno_idx}")
                
        except Exception as e:
            print(f"Error processing scene {scene_idx}, anno {anno_idx}: {e}")
            continue


if __name__ == "__main__":
    # [단계 1] 불확실성 통계 계산 (선택적)
    # 통계 계산은 항상 test_seen 데이터셋을 사용 (안정적인 기준값 확보)
    if cfgs.compute_uncertainty_stats:
        print("\n" + "=" * 60)
        print("STEP 1: Computing uncertainty statistics...")
        print("=" * 60)
        print("Note: Statistics are always computed from 'test_seen' split for consistency.")
        print("=" * 60)
        
        # 통계 계산용 데이터셋 (항상 test_seen 사용)
        stats_data = PT_dataset(dataset_root, split='test_seen', camera='realsense', use_color=False)
        u_min, u_max = compute_uncertainty_statistics(stats_data, split='test_seen')
        
        # 설정 파일 저장
        config_dir = os.path.dirname(checkpoint_path) if checkpoint_path != default_path else BASE_DIR
        config_path = os.path.join(config_dir, 'uncertainty_config.json')
        with open(config_path, 'w') as f:
            json.dump({
                'u_min': float(u_min),
                'u_max': float(u_max),
                'computed_from': 'test_seen',
                'description': 'Uncertainty normalization values (1% and 99% percentiles)'
            }, f, indent=2)
        print(f"\nUncertainty config saved to: {config_path}")
        print("Use this file with --uncertainty_config argument in future runs.")
        print("=" * 60 + "\n")
        
        # 계산된 값으로 inference 진행
        u_min_global = u_min
        u_max_global = u_max
    else:
        # [단계 2] Inference 실행
        u_min_global = u_min
        u_max_global = u_max
        
        if u_min_global is None or u_max_global is None:
            print("\n" + "=" * 60)
            print("WARNING: Using per-batch normalization (less stable)")
            print("For better results, run with --compute_uncertainty_stats first")
            print("=" * 60 + "\n")
    
    # Inference용 데이터셋 로드 (사용자가 지정한 split 사용)
    print("\n" + "=" * 60)
    print(f"STEP 2: Running inference on '{split}' split...")
    print("=" * 60)
    
    valid_data = PT_dataset(dataset_root, split=split, camera='realsense', use_color=False)
    
    # Scene 리스트 결정 (inference용)
    scene_list = []
    if split == 'test':
        scene_list = list(range(100, 190))
    elif split == 'test_seen':
        scene_list = list(range(100, 130))
    elif split == 'test_similar':
        scene_list = list(range(130, 160))
    elif split == 'test_novel':
        scene_list = list(range(160, 190))
    else:
        print('Invalid split')
        exit(1)
    
    # Inference 실행
    for scene_idx in scene_list:
        print(f"\nProcessing scene {scene_idx}...")
        inference(scene_idx, valid_data, 
                 u_min=u_min_global, u_max=u_max_global,
                 lam=cfgs.lam, u_max_safety_margin=cfgs.u_max_safety_margin)
    
    print("\n" + "=" * 60)
    print("Inference completed!")
    print(f"Results saved to: {dump_dir}")
    print(f"Used parameters: lambda={cfgs.lam:.2f}, u_max_safety_margin={cfgs.u_max_safety_margin:.2f}")
    print("=" * 60)

