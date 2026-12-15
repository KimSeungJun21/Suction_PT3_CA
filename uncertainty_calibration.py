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
import pandas as pd
from tqdm import tqdm
import random
from collections.abc import Mapping, Sequence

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
    pointcept_path = "/home/kimseungjun/task/PointTransformer/Pointcept"

if os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
    print(f"Pointcept path: {pointcept_path}")
else:
    print(f"Warning: Pointcept path not found: {pointcept_path}")
    print("Please set POINTCEPT_PATH environment variable or ensure Pointcept-main is in MPT_cross_attention/")

from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import (
    CenterShift, NormalizeColor, ToTensor, Collect, GridSample, SphereCrop
)
from model_utils.loader_utils import (CenterShift,NormalizeColor,ToTensor,Collect,GridSample,SphereCrop,
                                        CameraInfo, create_point_cloud_from_depth_image,get_workspace_mask)

from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(0)

parser = argparse.ArgumentParser()
parser.add_argument('--split', default='test_novel', help='dataset split [default: test_seen]')
parser.add_argument('--camera', default='realsense', help='camera to use [default: realsense]')
parser.add_argument('--dump_dir', default='figure_evidence', help='where to save')
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default='runs_PT/latest_model.pth', help='path to checkpoint')
parser.add_argument('--seg_model', default='uois', help='segmentation model [uois/uoais]')
parser.add_argument('--dataset_root', default='/home/kimseungjun/datasets/graspnet_data/suctionnet', help='where dataset is')
parser.add_argument('--voxel_size', type=float, default=0.005, help='voxel size for point cloud processing')
cfgs = parser.parse_args()
print(cfgs)

device = torch.device("cuda:{}".format(cfgs.gpu_id) if torch.cuda.is_available() else "cpu")
split = cfgs.split
dataset_root = cfgs.dataset_root
checkpoint_path = '/home/kimseungjun/task/PointTransformer/MPT_0402_2head_DWAloss/runs_PT/latest_model.pth'

dump_dir = os.path.join('experiment', cfgs.dump_dir)

torch.cuda.set_device(device)
os.makedirs(dump_dir, exist_ok=True)
analysis_save_path = os.path.join(dump_dir, 'summary_analysis')
os.makedirs(analysis_save_path, exist_ok=True)

# Load Model
print(f"Loading model from {checkpoint_path}")
net = PTCrossATT(hidden_dim=512, nhead=4).to(device)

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

def to_device(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    elif isinstance(data, Mapping): 
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes)): 
        return [to_device(d, device) for d in data]
    else:
        return data

def get_top_k_precision_fixed(df_pred, score_col, global_gt_set, k=50):
    if len(df_pred) < k: return 0.0
    top_k_pred = set(df_pred.nlargest(k, score_col).index)
    return len(top_k_pred.intersection(global_gt_set)) / k

def get_safe_unorm(df_curr, col, penalty_weight):
    clip_max = df_curr[col].quantile(0.95)
    clipped_s = df_curr[col].clip(upper=clip_max)
    c_min, c_max = clipped_s.min(), clipped_s.max()
    if c_max > c_min:
        u_norm = (clipped_s - c_min) / (c_max - c_min)
        return u_norm * penalty_weight 
    return pd.Series(0.0, index=df_curr.index)

def data_analyze(scene_idx, valid_data):
    all_anno_results = []
    target_k = 50
    penalty_list = [0.1, 0.3, 0.5]
    hard_threshold = 0.5 
    
    for anno_idx in tqdm(range(256), desc=f"Scene {scene_idx}", leave=False):
        samples, _, _ = valid_data.analyze_data(scene_idx, anno_idx)
        if len(samples) == 0: continue
            
        for start_idx, chunk in enumerate(chunk_list(samples, 4)):
            batch_data = unified_collate_fn(chunk)
            batch = to_device(batch_data, device)
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
            
            # GT 데이터 준비
            seal = label['seal_score'].float().to(device)
            wrench = label['wrench_score'].float().to(device)
            coll_gt = label.get('collision', torch.zeros_like(seal)).float().to(device)
            gt_score_raw = (seal * wrench)
            
            with torch.no_grad():
                pred_logit, pred_collision_logit = net(batch, pick_feature)
                pred_coll_prob = torch.sigmoid(pred_collision_logit)

            # Uncertainty 계산
            units = pred_logit.shape[-1] // 4
            gamma, v, alpha, beta = torch.split(pred_logit, units, dim=-1)
            eps = 1e-6
            gamma_raw = gamma.squeeze(-1) / 10.0
            ale_raw = beta / (alpha - 1 + eps)
            epi_raw = beta / (v * (alpha - 1 + eps) + eps)
            
            B = gamma_raw.shape[0] 
            
            for b in range(B):
                # Numpy 변환 및 데이터프레임 구성
                df_obj = pd.DataFrame({
                    'Pred_Score': gamma_raw[b].detach().cpu().numpy().flatten(),
                    'Pred_Coll_Prob': pred_coll_prob[b].detach().cpu().numpy().flatten(),
                    'Total_Unc': (epi_raw[b] + ale_raw[b]).detach().cpu().numpy().flatten(),
                    'GT_Score': gt_score_raw[b].detach().cpu().numpy().flatten(),
                    'Collision_GT': coll_gt[b].detach().cpu().numpy().flatten()
                })

                if len(df_obj) < target_k: continue
                
                # Global GT Top-K (평가 기준)
                df_obj['GT_Safe_Score'] = df_obj['GT_Score'] * (1 - df_obj['Collision_GT'])
                global_gt_set = set(df_obj.nlargest(target_k, 'GT_Safe_Score').index)

                # ---------------------------------------------------------
                # [그룹 분리] Safe(No Collision 예측) vs Coll(Collision 예측)
                # ---------------------------------------------------------
                df_safe = df_obj[df_obj['Pred_Coll_Prob'] <= hard_threshold].copy()
                df_coll = df_obj[df_obj['Pred_Coll_Prob'] > hard_threshold].copy()

                # 공통 Helper: 그룹 내 Min-Max Uncertainty 계산
                def get_local_u_norm(df):
                    if df.empty: return None
                    u_min, u_max = df['Total_Unc'].min(), df['Total_Unc'].max()
                    if u_max > u_min:
                        return (df['Total_Unc'] - u_min) / (u_max - u_min)
                    return np.zeros(len(df))

                # ---------------------------------------------------------
                # 1. Safe 그룹 분석 (Collision X 예측) -> Penalty & Boost
                # ---------------------------------------------------------
                if not df_safe.empty:
                    u_norm_safe = get_local_u_norm(df_safe)
                    for p in penalty_list:
                        p_str = f"p{p}"
                        
                        # Effect 1: Penalty
                        df_safe['Calib_1'] = df_safe['Pred_Score'] * (1.0 - p * u_norm_safe)
                        # Effect 2: Boost (점수 낮은 곳 Uncertainty 활용)
                        df_safe['Calib_2'] = df_safe['Calib_1'].copy()
                        df_zero = df_safe[df_safe['Pred_Score'] <= 1e-6].copy()
        
                        if not df_zero.empty:
                            # [핵심] 점수가 0인 애들 사이에서만 다시 0~1 정규화 (Min-Max)
                            u_norm_zero = get_local_u_norm(df_zero)
                            
                            # 정규화된 불확실성을 점수(Calib_2)에 반영 (0.5 가중치)
                            # .loc를 사용하여 원본 df_safe의 해당 인덱스에만 값 주입
                            df_safe.loc[df_zero.index, 'Calib_2'] += u_norm_zero * 0.5

                        ap1 = get_top_k_precision_fixed(df_safe, 'Calib_1', global_gt_set, k=target_k)
                        ap2 = get_top_k_precision_fixed(df_safe, 'Calib_2', global_gt_set, k=target_k)
                        
                        all_anno_results.append({'Scene': scene_idx, 'Method': 'Safe_Effect1', 'Penalty': p_str, 'Precision': ap1})
                        all_anno_results.append({'Scene': scene_idx, 'Method': 'Safe_Effect2', 'Penalty': p_str, 'Precision': ap2})

                # 기본 비교군 (Original)
                all_anno_results.append({'Scene': scene_idx, 'Method': 'Original_All', 'Penalty': 'p0.0', 'Precision': get_top_k_precision_fixed(df_obj, 'Pred_Score', global_gt_set, k=target_k)})

    return pd.DataFrame(all_anno_results)

import matplotlib.pyplot as plt
def save_df_as_image(df, filename):
    # 데이터 행 개수에 따라 이미지 높이를 유동적으로 조절
    fig, ax = plt.subplots(figsize=(12, len(df) * 0.6 + 1.5)) 
    ax.axis('off')
    ax.axis('tight')
    
    # 표 생성 (폰트 크기 및 색상 설정 가능)
    table = ax.table(cellText=df.values, 
                     colLabels=df.columns, 
                     loc='center', 
                     cellLoc='center',
                     colColours=["#f2f2f2"] * len(df.columns)) # 헤더 배경색
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5) # 표의 자간/행간 간격 조절
    
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    plt.close()


if __name__ == "__main__":
    valid_data = PT_dataset(dataset_root, split=split, camera='realsense', use_color=False)

    if split == 'test': scene_list = list(range(100, 190))
    elif split == 'test_seen': scene_list = list(range(100, 130))
    elif split == 'test_similar': scene_list = list(range(130, 160))
    elif split == 'test_novel': scene_list = list(range(160, 190))
    else: exit(1)

    final_dfs = []
    for scene_idx in scene_list:
        print(f"\nProcessing scene {scene_idx}...")
        scene_data = data_analyze(scene_idx, valid_data)
        
        if not scene_data.empty:
            # 💡 씬(Scene) 하나가 끝날 때마다 해당 씬의 AP 요약 테이블 출력
            scene_summary = scene_data.groupby(['Method', 'Penalty'])['Precision'].mean().reset_index()
            
            # 피벗 테이블을 이용해 보기 좋게 변환 (행: Method, 열: Penalty)
            pivot_scene = scene_summary.pivot(index='Method', columns='Penalty', values='Precision').reset_index()
            
            print(f"\n" + "="*60)
            print(f" 📊 [ Scene {scene_idx:03d} ] AP@50 Summary Table")
            print("="*60)
            print(pivot_scene.to_string(index=False))
            print("="*60 + "\n")

            
            image_filename = os.path.join(analysis_save_path, f'scene_{scene_idx:03d}.png')
            save_df_as_image(pivot_scene, image_filename)
            print(f"Saved: {image_filename}")
            
            # 전체 요약을 위해 데이터 저장
            scene_ap = scene_data.groupby(['Method', 'Penalty'])['Precision'].mean().reset_index()
            scene_ap['Scene_ID'] = scene_idx
            final_dfs.append(scene_ap)

            


    if final_dfs:
        # 1. 모든 씬의 데이터를 하나로 합침
        global_df = pd.concat(final_dfs, ignore_index=True)
        
        print("\n" + "#"*70)
        print(" 🏆 [FINAL REPORT] ALL SCENES mAP RESULTS")
        print("#"*70)

        # 2. Penalty 값들을 컬럼으로 보내서 한눈에 비교 (Pivot)
        # 행: Method, 열: Penalty, 값: Precision의 평균
        final_summary = global_df.groupby(['Method', 'Penalty'])['Precision'].mean().unstack()
        
        # 3. Original_All과 비교하기 쉽게 정렬 및 출력
        print(final_summary.to_string())
        print("-" * 70)

        # 4. CSV 또는 이미지로 최종 결과 저장
        final_summary.to_csv(os.path.join(analysis_save_path, 'global_final_results.csv'))
        save_df_as_image(final_summary.reset_index(), os.path.join(analysis_save_path, 'global_final_results.png'))
        
        print(f"✅ 최종 결과가 저장되었습니다: {analysis_save_path}")