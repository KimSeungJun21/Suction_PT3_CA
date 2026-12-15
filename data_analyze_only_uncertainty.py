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
import gc  # 메모리 관리를 위해 추가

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
                pred_score_logit,collision_score = net(inputs,pick_feature)
                #pred_score_logit = net(inputs,pick_feature)
                torch.cuda.empty_cache()
            
            all_pred_scores.append(pred_score_logit.detach().cpu())
            all_pred_collision.append(collision_score.detach().cpu())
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
        pred_collision_logit = torch.cat(all_pred_collision, dim=0)
        GT_score_logit = torch.cat(all_GT_scores, dim=0)   # (B_total, N, 1)
        GT_collision_logit = torch.cat(all_GT_collision, dim=0)  

        num_samples = pred_score_logit.shape[0] # B_total (해당 뷰에 있는 개별 샘플/물체 개수)

        # 🚨 여기서부터 물체(샘플) 개별로 루프를 돌면서 따로 그립니다!
        for obj_idx in range(num_samples):
            if obj_idx >= 5:  # 한 뷰당 5개의 물체(샘플)만 그리고 다음으로 넘어감
                break

            single_pred_logit = pred_score_logit[obj_idx]
            single_gt_score = GT_score_logit[obj_idx].view(-1, 1).cpu().numpy()
            single_gt_coll = GT_collision_logit[obj_idx].view(-1, 1).cpu().numpy()

            units = single_pred_logit.shape[-1] // 4
            gamma, v, alpha, beta = torch.split(single_pred_logit, units, dim=-1)

            eps = 1e-6
            # 1. Raw Uncertainty 계산
            aleatoric_raw = (beta / (alpha - 1 + eps)).view(-1).cpu().numpy()
            epistemic_raw = (beta / (v * (alpha - 1 + eps) + eps)).view(-1).cpu().numpy()
            total_unc_raw = aleatoric_raw + epistemic_raw
            
            # 2. Min-Max Scaled Uncertainty 계산 (0 ~ 1 범위로 정규화)
            def min_max_scale(arr):
                min_val, max_val = np.min(arr), np.max(arr)
                if max_val - min_val < eps: return np.zeros_like(arr)
                return (arr - min_val) / (max_val - min_val)

            aleatoric_scaled = min_max_scale(aleatoric_raw)
            epistemic_scaled = min_max_scale(epistemic_raw)
            total_unc_scaled = min_max_scale(total_unc_raw)
            
            # 예측값 및 GT 추출 (gamma를 10으로 나누는 로직 유지)
            gamma_np = (single_pred_logit[:, 0] / 10.0).cpu().numpy()
            gamma_flat = gamma_np.flatten()
            gt_score_flat = single_gt_score.flatten()

            # 3. X축 데이터: Absolute Error
            abs_error = np.abs(gt_score_flat - gamma_flat)

            # 마스크 및 클래스 정의
            gt_classes = [
                (gt_score_flat == 0, 'GT = 0', 'gray'),
                ((gt_score_flat > 0.0) & (gt_score_flat <= 0.2), '0 < GT <= 0.2', 'purple'),
                ((gt_score_flat > 0.2) & (gt_score_flat <= 0.4), '0.2 < GT <= 0.4', 'blue'),
                ((gt_score_flat > 0.4) & (gt_score_flat <= 0.6), '0.4 < GT <= 0.6', 'cyan'),
                ((gt_score_flat > 0.6) & (gt_score_flat <= 0.8), '0.6 < GT <= 0.8', 'orange'),
                ((gt_score_flat > 0.8) & (gt_score_flat <= 1.0), '0.8 < GT <= 1.0', 'red')
            ]
            
            gt_coll_flat = single_gt_coll.flatten()
            success_mask = (gt_coll_flat == 0)   
            collision_mask = (gt_coll_flat == 1) 

            # 3x3 서브플롯 생성 (세로 길이 18로 더 길게)
            fig, axes = plt.subplots(3, 3, figsize=(20, 18))
            
            # Y축 최대값 (아웃라이어 방지용)
            max_ale = np.percentile(aleatoric_raw, 99) if len(aleatoric_raw) > 0 else 1.0
            max_epi = np.percentile(epistemic_raw, 99) if len(epistemic_raw) > 0 else 1.0
            
            # zip으로 묶어서 열(Column) 단위로 순회
            uncertainties = [
                (aleatoric_raw, aleatoric_scaled, 'Aleatoric', max_ale),
                (epistemic_raw, epistemic_scaled, 'Epistemic', max_epi),
                (total_unc_raw, total_unc_scaled, 'Total Unc', max_ale + max_epi)
            ]

            for i, (unc_raw, unc_scaled, title, y_max) in enumerate(uncertainties):
                # -----------------------------------------------------
                # [1행] 충돌/비충돌 색상 + Raw Uncertainty
                # -----------------------------------------------------
                ax_top = axes[0, i]
                ax_top.scatter(abs_error[success_mask], unc_raw[success_mask], 
                               alpha=0.3, s=5, color='blue', label='Success')
                ax_top.scatter(abs_error[collision_mask], unc_raw[collision_mask], 
                               alpha=0.3, s=5, color='red', label='Collision')
                
                ax_top.set_xlabel('Absolute Error')
                ax_top.set_ylabel('Raw Uncertainty')
                ax_top.set_title(f'[Row 1: Coll/Succ] {title}')
                ax_top.set_ylim(-0.05 * y_max, y_max * 1.1) 
                ax_top.grid(True, alpha=0.3)
                ax_top.legend(markerscale=4, loc='upper right')

                # -----------------------------------------------------
                # [2행] GT 클래스 색상 + Raw Uncertainty
                # -----------------------------------------------------
                ax_mid = axes[1, i]
                for mask, label_name, color in gt_classes:
                    if np.any(mask):
                        ax_mid.scatter(abs_error[mask], unc_raw[mask], 
                                       alpha=0.4, s=5, color=color, label=label_name)
                
                ax_mid.set_xlabel('Absolute Error')
                ax_mid.set_ylabel('Raw Uncertainty')
                ax_mid.set_title(f'[Row 2: GT Class] {title}')
                ax_mid.set_ylim(-0.05 * y_max, y_max * 1.1) 
                ax_mid.grid(True, alpha=0.3)
                ax_mid.legend(markerscale=4, loc='upper right')

                # -----------------------------------------------------
                # [3행] GT 클래스 색상 + Min-Max Scaled Uncertainty
                # -----------------------------------------------------
                ax_bot = axes[2, i]
                for mask, label_name, color in gt_classes:
                    if np.any(mask):
                        ax_bot.scatter(abs_error[mask], unc_scaled[mask], 
                                       alpha=0.4, s=5, color=color, label=label_name)
                
                ax_bot.set_xlabel('Absolute Error')
                ax_bot.set_ylabel('Min-Max Scaled Uncertainty')
                ax_bot.set_title(f'[Row 3: Min-Max] {title}')
                ax_bot.set_ylim(-0.05, 1.05) # 정규화 되었으므로 0~1 고정
                ax_bot.grid(True, alpha=0.3)
                ax_bot.legend(markerscale=4, loc='upper right')

            plt.suptitle(f'Scene: {scene_idx}, Anno: {anno_idx}, Object: {obj_idx} | Uncertainty Analysis', fontsize=20)
            plt.tight_layout(rect=[0, 0, 1, 0.96]) 

            # 저장 및 메모리 해제
            scene_dir = os.path.join(score_uncertainty_path, f'scene_{scene_idx:03d}')
            os.makedirs(scene_dir, exist_ok=True)
            file_name_unc = f'unc_analysis_scene{scene_idx:03d}_anno{anno_idx:03d}_obj{obj_idx:03d}.png'
            
            plt.savefig(os.path.join(scene_dir, file_name_unc), dpi=150)
            
            # [중요] 메모리 누수 완벽 차단
            fig.clf()
            plt.close(fig)
            plt.close('all')

        # 🚨 [추가] 하나의 Anno(카메라 뷰) 전체 종합 시각화 🚨
        # 배치 차원(B_total)과 포인트 차원(N)을 모두 한 번에 계산
        units = pred_score_logit.shape[-1] // 4
        gamma_all, v_all, alpha_all, beta_all = torch.split(pred_score_logit, units, dim=-1)

        eps = 1e-6
        # 전체 데이터 Raw Uncertainty 계산
        aleatoric_raw_all = (beta_all / (alpha_all - 1 + eps)).view(-1).cpu().numpy()
        epistemic_raw_all = (beta_all / (v_all * (alpha_all - 1 + eps) + eps)).view(-1).cpu().numpy()
        total_unc_raw_all = aleatoric_raw_all + epistemic_raw_all
        
        # 전체 데이터 Min-Max 스케일링
        def min_max_scale(arr):
            min_val, max_val = np.min(arr), np.max(arr)
            if max_val - min_val < eps: return np.zeros_like(arr)
            return (arr - min_val) / (max_val - min_val)

        aleatoric_scaled_all = min_max_scale(aleatoric_raw_all)
        epistemic_scaled_all = min_max_scale(epistemic_raw_all)
        total_unc_scaled_all = min_max_scale(total_unc_raw_all)

        # 전체 예측값 및 GT 추출 (모두 1차원 flatten)
        gamma_np_all = (gamma_all[:, :, 0] / 10.0).cpu().numpy().flatten()
        gt_score_flat_all = GT_score_logit.view(-1).cpu().numpy()
        gt_coll_flat_all = GT_collision_logit.view(-1).cpu().numpy()

        abs_error_all = np.abs(gt_score_flat_all - gamma_np_all)

        gt_classes_all = [
            (gt_score_flat_all == 0, 'GT = 0', 'gray'),
            ((gt_score_flat_all > 0.0) & (gt_score_flat_all <= 0.2), '0 < GT <= 0.2', 'purple'),
            ((gt_score_flat_all > 0.2) & (gt_score_flat_all <= 0.4), '0.2 < GT <= 0.4', 'blue'),
            ((gt_score_flat_all > 0.4) & (gt_score_flat_all <= 0.6), '0.4 < GT <= 0.6', 'cyan'),
            ((gt_score_flat_all > 0.6) & (gt_score_flat_all <= 0.8), '0.6 < GT <= 0.8', 'orange'),
            ((gt_score_flat_all > 0.8) & (gt_score_flat_all <= 1.0), '0.8 < GT <= 1.0', 'red')
        ]
        
        success_mask_all = (gt_coll_flat_all == 0)   
        collision_mask_all = (gt_coll_flat_all == 1) 

        # 전체 데이터를 위한 3x3 도화지 생성
        fig, axes = plt.subplots(3, 3, figsize=(20, 18))
        
        max_ale_all = np.percentile(aleatoric_raw_all, 99) if len(aleatoric_raw_all) > 0 else 1.0
        max_epi_all = np.percentile(epistemic_raw_all, 99) if len(epistemic_raw_all) > 0 else 1.0
        
        uncertainties_all = [
            (aleatoric_raw_all, aleatoric_scaled_all, 'Aleatoric', max_ale_all),
            (epistemic_raw_all, epistemic_scaled_all, 'Epistemic', max_epi_all),
            (total_unc_raw_all, total_unc_scaled_all, 'Total Unc', max_ale_all + max_epi_all)
        ]

        for i, (unc_raw, unc_scaled, title, y_max) in enumerate(uncertainties_all):
            # [1행] 충돌/비충돌 
            ax_top = axes[0, i]
            ax_top.scatter(abs_error_all[success_mask_all], unc_raw[success_mask_all], 
                           alpha=0.2, s=3, color='blue', label='Success') # 포인트 많으므로 점 크기(s)와 투명도(alpha) 줄임
            ax_top.scatter(abs_error_all[collision_mask_all], unc_raw[collision_mask_all], 
                           alpha=0.2, s=3, color='red', label='Collision')
            ax_top.set_xlabel('Absolute Error'); ax_top.set_ylabel('Raw Uncertainty')
            ax_top.set_title(f'[Row 1: Coll/Succ] {title}')
            ax_top.set_ylim(-0.05 * y_max, y_max * 1.1); ax_top.grid(True, alpha=0.3)
            ax_top.legend(markerscale=5, loc='upper right')

            # [2행] GT 클래스 + Raw
            ax_mid = axes[1, i]
            for mask, label_name, color in gt_classes_all:
                if np.any(mask):
                    ax_mid.scatter(abs_error_all[mask], unc_raw[mask], 
                                   alpha=0.2, s=3, color=color, label=label_name)
            ax_mid.set_xlabel('Absolute Error'); ax_mid.set_ylabel('Raw Uncertainty')
            ax_mid.set_title(f'[Row 2: GT Class] {title}')
            ax_mid.set_ylim(-0.05 * y_max, y_max * 1.1); ax_mid.grid(True, alpha=0.3)
            ax_mid.legend(markerscale=5, loc='upper right')

            # [3행] GT 클래스 + Min-Max
            ax_bot = axes[2, i]
            for mask, label_name, color in gt_classes_all:
                if np.any(mask):
                    ax_bot.scatter(abs_error_all[mask], unc_scaled[mask], 
                                   alpha=0.2, s=3, color=color, label=label_name)
            ax_bot.set_xlabel('Absolute Error'); ax_bot.set_ylabel('Min-Max Scaled Unc')
            ax_bot.set_title(f'[Row 3: Min-Max] {title}')
            ax_bot.set_ylim(-0.05, 1.05); ax_bot.grid(True, alpha=0.3)
            ax_bot.legend(markerscale=5, loc='upper right')

        plt.suptitle(f'Scene: {scene_idx}, Anno: {anno_idx} | AGGREGATED Uncertainty (All Objects)', fontsize=22, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96]) 

        # ALL_OBJS라는 이름으로 저장
        scene_dir = os.path.join(score_uncertainty_path, f'scene_{scene_idx:03d}')
        os.makedirs(scene_dir, exist_ok=True)
        file_name_unc_all = f'unc_analysis_scene{scene_idx:03d}_anno{anno_idx:03d}_ALL_OBJS.png'
        plt.savefig(os.path.join(scene_dir, file_name_unc_all), dpi=150)
        
        fig.clf()
        plt.close(fig)
        plt.close('all')

        # =================================================================
        # [기존 코드] 이 아래부터 메모리 해제 유지!
        # =================================================================
        del pred_score_logit, pred_collision_logit, GT_score_logit, GT_collision_logit
        del gamma_all, v_all, alpha_all, beta_all  # 방금 쓴 것도 날려줍니다
        import gc
        gc.collect()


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

