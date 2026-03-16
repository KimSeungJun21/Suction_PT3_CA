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
from pathlib import Path
current_file_path = Path(__file__).resolve()
path = Path(current_file_path)
work_path = str(path.parent.parent)
sys.path.insert(0, work_path)

# Add paths for MPT model
os.environ.pop("BOOST_ROOT", None)
from sklearn.preprocessing import MinMaxScaler
# Pointcept 라이브러리 경로 설정
pointcept_path = os.environ.get('POINTCEPT_PATH', None)
if pointcept_path is None:
    # 프로젝트 내 Pointcept-main 디렉토리 찾기
    #base_dir = os.path.dirname(os.path.abspath(__file__))
    #pointcept_path = os.path.join(base_dir, 'MPT_cross_attention_0119', 'Pointcept-main')
    
    # Pointcept-main이 없으면 기본 경로 시도
    #if not os.path.exists(pointcept_path):
    pointcept_path = "/home/kimseungjun/task/PointTransformer/Pointcept"

if os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
    print(f"Pointcept path: {pointcept_path}")
else:
    print(f"Warning: Pointcept path not found: {pointcept_path}")
    print("Please set POINTCEPT_PATH environment variable or ensure Pointcept-main is in MPT_cross_attention/")
#from utils.data_utils import CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask
from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import (
    CenterShift, NormalizeColor, ToTensor, Collect, GridSample, SphereCrop
)
from model_utils.loader_utils import (CenterShift,NormalizeColor,ToTensor,Collect,GridSample,SphereCrop,
                                        CameraInfo, create_point_cloud_from_depth_image,get_workspace_mask)

from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn
import matplotlib.pyplot as plt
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
suction_height = 0.1
suction_radius = 0.01
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
default_path = os.path.join(BASE_DIR, 'runs_PT', 'latest_model.pth')


parser = argparse.ArgumentParser()
parser.add_argument('--split', default='test_novel', help='dataset split [default: test_seen]')
parser.add_argument('--camera', default='realsense', help='camera to use [default: realsense]')
parser.add_argument('--dump_dir', default='figue_evidence', help='where to save')
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default=default_path, help='path to checkpoint')
parser.add_argument('--seg_model', default='uois', help='segmentation model [uois/uoais]')
parser.add_argument('--dataset_root', default='/home/kimseungjun/datasets/graspnet_data/suctionnet', help='where dataset is')
parser.add_argument('--voxel_size', type=float, default=0.005, help='voxel size for point cloud processing')
cfgs = parser.parse_args()
print(cfgs)

device = torch.device("cuda:{}".format(cfgs.gpu_id) if torch.cuda.is_available() else "cpu")
split = cfgs.split
camera = cfgs.camera
dataset_root = cfgs.dataset_root
checkpoint_path = cfgs.checkpoint_path
seg_model = cfgs.seg_model
voxel_size = cfgs.voxel_size

if seg_model not in ['uoais', 'uois']:
    raise ValueError('unsupported segmentation model: ' + seg_model)

dump_dir = os.path.join('experiment', cfgs.dump_dir)
torch.cuda.set_device(device)
#suction_dir = os.path.join(dump_dir, split, 'scene_%04d'%scene_idx, camera, 'suction')
os.makedirs(dump_dir, exist_ok=True)


score_uncertainty_path = os.path.join(dump_dir,'uncertainty')
os.makedirs(score_uncertainty_path, exist_ok=True)

pred_vs_gt_path = os.path.join(dump_dir,'pred_vs_gt')
os.makedirs(pred_vs_gt_path, exist_ok=True)
# Load MPT model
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
    print(f"Warning: Checkpoint not found at {checkpoint_path}, using untrained model")
net.eval()

def chunk_list(lst, chunk_size):
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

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
def analyze_top_k(df, score_col='Pred_Score', k=50):
    """
    특정 점수(score_col)를 기준으로 상위 k개를 뽑았을 때의 정밀도 분석
    """
    # 1. 모델 예측 기준 상위 K개 (score_col을 기준으로 정렬!)
    top_k_pred_idx = set(df.nlargest(k, score_col).index)
    
    # 2. 실제 정답(GT) 기준 상위 K개 (이건 항상 GT_Score 기준)
    top_k_gt_idx = set(df.nlargest(k, 'GT_Score').index)
    
    # 3. 교집합(Intersection) 계산
    common_points = top_k_pred_idx.intersection(top_k_gt_idx)
    intersection_count = len(common_points)
    precision_at_k = intersection_count / k if k > 0 else 0
    
    # 4. 모델이 뽑은 Top K들의 실제 GT 점수 평균
    # (보정된 점수로 뽑았더라도, 평가는 '실제 GT 점수'로 해야 함)
    avg_gt_of_pred_top_k = df.loc[list(top_k_pred_idx), 'GT_Score'].mean()
    
    return {
        'precision': precision_at_k,
        'common_count': intersection_count,
        'model_topk_gt_avg': avg_gt_of_pred_top_k
    }
def get_top_k_precision(df, score_col, gt_col='GT_Score', k=50):
    if len(df) < k: return 0.0
    # 모델이 선택한 Top-K
    top_k_pred = set(df.nlargest(k, score_col).index)
    # 실제 정답(GT) Top-K (gt_col 인자 사용)
    top_k_gt = set(df.nlargest(k, gt_col).index)
    return len(top_k_pred.intersection(top_k_gt)) / k

def get_tiered_top_k_precision(df, raw_score_col, calib_score_col, gt_col, k_initial=200, k_final=50):
    if len(df) < k_initial: 
        # 데이터가 200개보다 적으면 그냥 보정 점수 기준으로 k_final개 추출
        return get_top_k_precision(df, calib_score_col, gt_col=gt_col, k=k_final)
    
    # 1단계: 원본 점수(Pred_Score) 기준 상위 200개 추출
    df_top_initial = df.nlargest(k_initial, raw_score_col)
    
    # 2단계: 그 200개 안에서 보정 점수(calib_score_col) 기준 상위 50개 추출
    top_k_pred_idx = set(df_top_initial.nlargest(k_final, calib_score_col).index)
    
    # 실제 정답(GT) Top-50 (전체 데이터 기준)
    top_k_gt_idx = set(df.nlargest(k_final, gt_col).index)
    
    return len(top_k_pred_idx.intersection(top_k_gt_idx)) / k_final

    
def draw_comparison_plot(data, title, filename):
    comp_save_path = os.path.join(dump_dir, 'calibration_comparison')
    os.makedirs(comp_save_path, exist_ok=True) # 폴더가 없으면 생성 (있으면 무시)
    plt.figure(figsize=(20, 8))
    sns.set_style("whitegrid")
    ax = sns.barplot(data=data, x='Batch_ID', y='Precision', hue='Method', palette='Set2')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', padding=3, fontsize=10)
    plt.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='50% Target')
    plt.title(title, fontsize=18, fontweight='bold')
    plt.ylim(0, 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(comp_save_path, filename), dpi=150)
    plt.close()

def save_bar_chart(df, gt_type, filename,target_k):
    comp_save_path = os.path.join(dump_dir, 'calibration_comparison')
    os.makedirs(comp_save_path, exist_ok=True) # 폴더가 없으면 생성 (있으면 무시)

    plt.figure(figsize=(20, 8))
    sns.set_style("whitegrid")
    
    # 해당 GT Type만 필터링 (Standard or Safe)
    plot_data = df[df['Type'] == gt_type]
    
    ax = sns.barplot(data=plot_data, x='Batch_ID', y='Precision', hue='Method', palette='Set2')
    
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', padding=3, fontsize=10)

    plt.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='50% Target')
    plt.title(f'Top-{target_k} Precision: {gt_type} (Scene {scene_idx})', fontsize=18, fontweight='bold')
    plt.ylabel(f'Precision @ {target_k}', fontsize=14)
    plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    plt.ylim(0, 1.15)
    plt.tight_layout()
    
    plt.savefig(os.path.join(comp_save_path, filename), dpi=150)
    plt.close()

##########
TOTAL_SCENE_NUM = 190
from tqdm import tqdm
import open3d as o3d
import seaborn as sns
import pandas as pd
def data_analyze(scene_idx,valid_data):
    for anno_idx in range(256):
        samples,pick_suction_points,pick_normal_points = valid_data.analyze_data(scene_idx,anno_idx)
    
        chunk_size = 1  # or 5
        all_pred_scores = []
        all_pred_collision = []
        all_GT_scores = []
        all_GT_collision = []
        batch_stats = []
        start = 0
        for chunk in chunk_list(samples, chunk_size):
            batch_data = unified_collate_fn(chunk)
            batch = to_device(batch_data, device)
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
            inputs = batch
            seal_label_score = label['seal_score'].float().cuda()         # (B, N)
            wrench_label_score = label['wrench_score'].float().cuda()
            collision_label = label.get('collision', torch.zeros_like(seal_label_score)).float().to(device)  # (B, N)

            with torch.no_grad():
#                pred_score_logit,collision_score = net(inputs,pick_feature)
                pred_score_logit = net(inputs,pick_feature)

            all_pred_scores.append(pred_score_logit.detach().cpu())
#            all_pred_collision.append(collision_score.detach().cpu())
            gt_score_batch = (seal_label_score * wrench_label_score).detach().cpu()
            all_GT_scores.append(gt_score_batch)
            all_GT_collision.append(collision_label.detach().cpu())
            

# 현재 배치의 예측 점수(gamma) 추출
            units = pred_score_logit.shape[-1] // 4
            gamma, v, alpha, beta = torch.split(pred_score_logit, units, dim=-1)            
            gamma_vals = gamma.detach().cpu().numpy().flatten()
            eps = 1e-6
            
            # 값들을 numpy로 변환
            gamma_vals = gamma.detach().cpu().numpy().flatten()
            # Aleatoric: beta / (alpha - 1)
            ale_vals = (beta / (alpha - 1 + eps)).detach().cpu().numpy().flatten()
            # Epistemic: beta / (v * (alpha - 1))
            epi_vals = (beta / (v * (alpha - 1 + eps) + eps)).detach().cpu().numpy().flatten()
            
            # 배치별 데이터 저장 (Uncertainty 키값 추가)
            gt_score_batch = (seal_label_score * wrench_label_score).detach().cpu()
            gt_vals = gt_score_batch.numpy().flatten() # GT 값 추출
            coll_vals = collision_label.detach().cpu().numpy().flatten()
            # 배치별 데이터 저장 (GT_Score 추가)
            for g, e, a, gt, c in zip(gamma_vals, epi_vals, ale_vals, gt_vals, coll_vals):
    #            for g, e, a, gt in zip(gamma_vals, epi_vals, ale_vals, gt_vals):
                batch_stats.append({
                    'Batch_ID': f'B{start:02d}', 
                    'Pred_Score': g,
                    'GT_Score': gt,
                    'Collision': c,  # <--- 충돌 점수 추가
                    'Epistemic': e,
                    'Aleatoric': a
                })
            
            # # 배치별 데이터 저장 (Batch ID와 예측값)
            # for val in gamma_vals:
            #     batch_stats.append({'Batch_ID': f'B{start:02d}', 'Pred_Score': val})
            start +=1

            torch.cuda.empty_cache()  # optional but helpful

        pred_score_logit = torch.cat(all_pred_scores, dim=0)   # (B_total, N, 1)
        #pred_collision_logit = torch.cat(all_pred_collision, dim=0)
        GT_score_logit = torch.cat(all_GT_scores, dim=0)   # (B_total, N, 1)
        GT_collision_logit = torch.cat(all_GT_collision, dim=0)  

        units = pred_score_logit.shape[-1] // 4
        gamma, v, alpha, beta = torch.split(pred_score_logit, units, dim=-1)

        total_evidence = 2*v+alpha
        ######################################3
        """
        점수를 얼마나 정교하게 예측했는지가 evidence와 관련이 있는가?(not collision)
        """
        gamma_np = gamma.view(-1, 1).cpu().numpy()
        evidence_np = total_evidence.view(-1, 1).cpu().numpy()

        gt_score_np = GT_score_logit.view(-1, 1).cpu().numpy()
        GT_collision_np = GT_collision_logit.view(-1, 1).cpu().numpy()

        # 2. Min-Max 스케일러 생성 및 적용
        scaler = MinMaxScaler()

        # 점수 정규화 (보통 이미 0~1 사이라면 생략 가능)
        gamma_norm = scaler.fit_transform(gamma_np)

        ################################################################
        eps = 1e-6
        # 1. 원본 Uncertainty 계산 (스케일링 절대 금지!)
        aleatoric_np = (beta / (alpha - 1 + eps)).view(-1).cpu().numpy()
        epistemic_np = (beta / (v * (alpha - 1 + eps) + eps)).view(-1).cpu().numpy()
        total_unc_np = aleatoric_np + epistemic_np
        
        gamma_flat = gamma_np.flatten()
        
        # 2. GT 기준으로 마스크(Mask) 생성: 충돌(Collision) vs 성공(Success)
        # collision_label이 1이면 충돌, 0이면 성공이라고 가정
        collision_mask = GT_collision_logit.view(-1).cpu().numpy() == 1.0
        success_mask = ~collision_mask

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # 3. Y축을 보기 좋게 제한 (극단적인 아웃라이어가 그래프를 망치는 것 방지)
        # 상위 1% 정도의 극단값은 잘라내고 보여주는 것이 패턴 분석에 좋습니다.
        max_ale = np.percentile(aleatoric_np, 99)
        max_epi = np.percentile(epistemic_np, 99)
        
        uncertainties = [
            (aleatoric_np, 'Aleatoric (Data Noise)', max_ale),
            (epistemic_np, 'Epistemic (Model Knowledge)', max_epi),
            (total_unc_np, 'Total Uncertainty', max_ale + max_epi)
        ]

        for i, (unc_data, title, y_max) in enumerate(uncertainties):
            ax = axes[i]
            
            # 성공 데이터는 파란색 (파지 성공)
            ax.scatter(gamma_flat[success_mask], unc_data[success_mask], 
                       alpha=0.3, s=5, color='blue', label='Success (GT)')
            
            # 충돌 데이터는 빨간색 (파지 실패/충돌)
            ax.scatter(gamma_flat[collision_mask], unc_data[collision_mask], 
                       alpha=0.3, s=5, color='red', label='Collision (GT)')
            
            ax.set_xlabel('Predicted Score (Gamma)')
            ax.set_ylabel('Raw Uncertainty Value')
            ax.set_title(title)
            
            # Y축 한계치 설정 (극단값 제외하고 패턴 보기)
            ax.set_ylim(-0.05 * y_max, y_max * 1.1) 
            ax.grid(True, alpha=0.3)
            ax.legend() # 범례 추가

        plt.suptitle(f'Scene: {scene_idx}, Anno: {anno_idx} | Raw Uncertainty Analysis', fontsize=16)
        plt.tight_layout()

        # 저장
        file_name_unc = f'uncertainty_analysis_scene{scene_idx:03d}_anno{anno_idx:03d}.png'
        plt.savefig(os.path.join(score_uncertainty_path, file_name_unc), dpi=150)
        plt.close()

        ################################################################
        eps = 1e-6
        # 1. 원본 Uncertainty 계산 (스케일링 절대 금지!)
        aleatoric_np = (beta / (alpha - 1 + eps)).view(-1).cpu().numpy()
        epistemic_np = (beta / (v * (alpha - 1 + eps) + eps)).view(-1).cpu().numpy()
        total_unc_np = aleatoric_np + epistemic_np
        
        gamma_flat = gamma_np.flatten()
        
        # 2. GT 기준으로 기본 마스크 생성
        collision_mask = GT_collision_logit.view(-1).cpu().numpy() == 1.0
        success_mask = ~collision_mask

        # 🚀 3. [추가] 예측값(Gamma)이 0 근처인 데이터 제외 마스크 생성
        # 딥러닝 특성상 정확히 0.0이 아닐 수 있으므로 작은 임계값 사용 (필요시 조정)
        pred_threshold = 0.2
        valid_pred_mask = gamma_flat > pred_threshold

        # 최종 플롯용 마스크 (GT 조건 AND 예측값 조건)
        plot_success_mask = success_mask & valid_pred_mask
        plot_collision_mask = collision_mask & valid_pred_mask

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # 🚀 4. [수정] 0으로 예측된 것을 제외한 '남은 데이터' 기준으로 Y축 재설정
        # 이렇게 해야 Y축이 바닥에 붙어있던 나머지 점들에 맞춰 예쁘게 확대(Zoom-in)됩니다.
        valid_ale = aleatoric_np[valid_pred_mask]
        valid_epi = epistemic_np[valid_pred_mask]
        
        # 만약 valid 데이터가 아예 없을 경우를 대비한 안전장치
        if len(valid_ale) > 0:
            max_ale = np.percentile(valid_ale, 99)
            max_epi = np.percentile(valid_epi, 99)
        else:
            max_ale, max_epi = 1.0, 1.0
        
        uncertainties = [
            (aleatoric_np, 'Aleatoric (Data Noise)', max_ale),
            (epistemic_np, 'Epistemic (Model Knowledge)', max_epi),
            (total_unc_np, 'Total Uncertainty', max_ale + max_epi)
        ]

        for i, (unc_data, title, y_max) in enumerate(uncertainties):
            ax = axes[i]
            
            # 성공 데이터 (파란색)
            ax.scatter(gamma_flat[plot_success_mask], unc_data[plot_success_mask], 
                       alpha=0.4, s=5, color='blue', label='Success (GT)')
            
            # 충돌 데이터 (빨간색)
            ax.scatter(gamma_flat[plot_collision_mask], unc_data[plot_collision_mask], 
                       alpha=0.4, s=5, color='red', label='Collision (GT)')
            
            ax.set_xlabel('Predicted Score (Gamma)')
            ax.set_ylabel('Raw Uncertainty Value')
            ax.set_title(title)
            
            # Y축 한계치 설정 (0 예측 데이터가 빠진 상태의 최대치 적용)
            ax.set_ylim(-0.05 * y_max, y_max * 1.1) 
            ax.grid(True, alpha=0.3)
            ax.legend()

        plt.suptitle(f'Scene: {scene_idx}, Anno: {anno_idx} | Uncertainty (Excluding Pred~0)', fontsize=16)
        plt.tight_layout()

        # 저장 (이름을 조금 바꿔서 원본과 비교하기 쉽게 만듦)
        file_name_unc = f'uncertainty_analysis_scene{scene_idx:03d}_anno{anno_idx:03d}_no_zeros.png'
        plt.savefig(os.path.join(score_uncertainty_path, file_name_unc), dpi=150)
        plt.close()

if __name__ == "__main__":
    scene_list = []
    valid_data=PT_dataset(dataset_root,split=split,camera='realsense', use_color=False)

    if split == 'test':
        for i in range(100, 190):
            scene_list.append(i)
    elif split == 'test_seen':
        for i in range(100, 130):
            scene_list.append(i)
    elif split == 'test_similar':
        for i in range(130, 160):
            scene_list.append(i)
    elif split == 'test_novel':
        for i in range(160, 190):
            scene_list.append(i)
    else:
        print('invalid split')
        exit(1)

    for scene_idx in scene_list:
        print(f"Processing scene {scene_idx}...")
        data_analyze(scene_idx,valid_data)

