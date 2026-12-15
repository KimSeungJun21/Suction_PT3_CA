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
import matplotlib.pyplot as plt
import seaborn as pd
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
import seaborn as sns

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
#checkpoint_path = cfgs.checkpoint_path
checkpoint_path = '/home/kimseungjun/task/PointTransformer/MPT_0402_2head_DWAloss/runs_PT/latest_model.pth'

dump_dir = os.path.join('experiment', cfgs.dump_dir)

torch.cuda.set_device(device)
os.makedirs(dump_dir, exist_ok=True)
vis_save_path = os.path.join(dump_dir, 'pointcloud_visualizations')
os.makedirs(vis_save_path, exist_ok=True)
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
    hard_threshold = 0.5 # 충돌 확률 50% 이상은 잘라냄
    
    vis_count = 0 # 시각화 저장 카운터
    
    for anno_idx in tqdm(range(256), desc=f"Scene {scene_idx}", leave=False):
        samples, _, _ = valid_data.analyze_data(scene_idx, anno_idx)
        if len(samples) == 0: continue
            
        for start_idx, chunk in enumerate(chunk_list(samples, 4)):
            batch_data = unified_collate_fn(chunk)
            batch = to_device(batch_data, device)
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
            
            seal = label['seal_score'].float().to(device)
            wrench = label['wrench_score'].float().to(device)
            coll = label.get('collision', torch.zeros_like(seal)).float().to(device)
            gt_score_raw = (seal * wrench)
            
            with torch.no_grad():
                pred_logit, pred_collision_logit = net(batch, pick_feature)
                pred_coll_prob = torch.sigmoid(pred_collision_logit) # 충돌 확률 (0~1)

            units = pred_logit.shape[-1] // 4
            gamma, v, alpha, beta = torch.split(pred_logit, units, dim=-1)
            eps = 1e-6

            # --- [핵심] Collision 기반 Hard Masking ---
            masked_gamma = gamma.clone()
            masked_gamma[pred_coll_prob > hard_threshold] = -1e9 

            gamma_raw = masked_gamma.squeeze(-1) / 10.0
            ale_raw = beta / (alpha - 1 + eps)
            epi_raw = beta / (v * (alpha - 1 + eps) + eps)
            
            masked_gamma = gamma.clone()
            masked_gamma[pred_coll_prob > hard_threshold] = -1e9 

            gamma_raw = masked_gamma.squeeze(-1) / 10.0
            
            # 👇 시각화용: 패널티(-1e9) 먹이지 않은 순수 예측 점수
            vis_gamma_raw = gamma.squeeze(-1) / 10.0

            B = gamma_raw.shape[0] 
            
            for b in range(B):
                pred_b = gamma_raw[b].detach().cpu().numpy().flatten()
                epi_b = epi_raw[b].detach().cpu().numpy().flatten()
                ale_b = ale_raw[b].detach().cpu().numpy().flatten()
                tot_b = epi_b + ale_b  
                gt_b = gt_score_raw[b].detach().cpu().numpy().flatten()
                coll_b = coll[b].detach().cpu().numpy().flatten()
                pred_coll_prob_b = pred_coll_prob[b].detach().cpu().numpy().flatten()
                coord_b = label['coord'][b].detach().cpu().numpy()
                pred_b_vis = vis_gamma_raw[b].detach().cpu().numpy().flatten()
                # ==========================================
                # 💡 여기부터: 2D 상관관계 산점도 시각화 코드 시작
                # ==========================================
                fig, axes = plt.subplots(1, 3, figsize=(22, 6))
                
                # 마스킹: 충돌 여부에 따라 데이터를 분리
                gt_safe_mask = (coll_b == 0)
                gt_coll_mask = (coll_b > 0)
                
                pred_safe_mask = (pred_coll_prob_b <= hard_threshold)
                pred_coll_mask = (pred_coll_prob_b > hard_threshold)

                def plot_2d_scatter(ax, x, y, c_val, mask_safe, mask_coll, label_safe, label_coll, title):
                    # 안전한 포인트 (O 마커)
                    sc = ax.scatter(x[mask_safe], y[mask_safe], c=c_val[mask_safe], cmap='magma', 
                                    marker='o', s=15, alpha=0.6, label=label_safe,
                                    vmin=c_val.min(), vmax=c_val.max())
                    # 충돌 포인트 (X 마커)
                    ax.scatter(x[mask_coll], y[mask_coll], c=c_val[mask_coll], cmap='magma', 
                               marker='x', s=30, alpha=0.9, label=label_coll,
                               vmin=c_val.min(), vmax=c_val.max())
                    
                    ax.set_xlabel('GT Score (Actual)', fontsize=12)
                    ax.set_ylabel('Predicted Score', fontsize=12)
                    ax.set_title(title, fontsize=14, fontweight='bold')
                    
                    lims = [
                        np.min([ax.get_xlim(), ax.get_ylim()]),  
                        np.max([ax.get_xlim(), ax.get_ylim()]),  
                    ]
                    ax.plot(lims, lims, 'k--', alpha=0.3, zorder=0, label='Ideal (y=x)')
                    ax.legend(loc='upper left')
                    
                    cbar = fig.colorbar(sc, ax=ax)
                    cbar.set_label('Uncertainty', rotation=270, labelpad=15)

                plot_2d_scatter(axes[0], gt_b, pred_b_vis, tot_b, gt_safe_mask, gt_coll_mask, 
                                'Safe (GT)', 'Collision (GT)', 'Total Unc. & GT Collision')
                
                plot_2d_scatter(axes[1], gt_b, pred_b_vis, epi_b, pred_safe_mask, pred_coll_mask, 
                                'Safe (Pred)', 'Collision (Pred)', 'Epistemic Unc. & Pred Collision')
                
                plot_2d_scatter(axes[2], gt_b, pred_b_vis, ale_b, pred_safe_mask, pred_coll_mask, 
                                'Safe (Pred)', 'Collision (Pred)', 'Aleatoric Unc. & Pred Collision')
                
                plt.tight_layout()
                save_name = f'scene_{scene_idx:03d}_anno_{anno_idx:03d}_chunk_{start_idx}_obj_{b}_scatter.png'
                plt.savefig(os.path.join(vis_save_path, save_name), dpi=150, facecolor='white')
                plt.close(fig)
                # ==========================================
                # 💡 여기까지: 시각화 코드 끝
                # ==========================================

                # 아래부터는 기존 데이터프레임 생성 코드 그대로 유지
                df_obj = pd.DataFrame({
                    'Pred_Score': pred_b,
                    'Pred_Coll_Prob': pred_coll_prob_b,
                    'Epistemic': epi_b,
                    'Aleatoric': ale_b,
                    'Total': tot_b,      
                    'GT_Score': gt_b,
                    'Collision': coll_b
                })
                # ==========================================
                # 🚨 여기부터 복구해야 합니다! (평가 지표 계산 로직)
                # ==========================================
                if len(df_obj) < target_k: continue
                    
                df_obj['GT_Safe'] = df_obj['GT_Score'] * (1 - df_obj['Collision'])
                global_gt_set = set(df_obj.nlargest(target_k, 'GT_Safe').index)
                
                df_safe = df_obj[df_obj['Pred_Coll_Prob'] <= hard_threshold].copy()
                if len(df_safe) < target_k: df_safe = df_obj.copy()

                df_base = df_safe[df_safe['Pred_Score'] >= 0.05].copy()
                if len(df_base) < target_k: df_base = df_safe.copy()

                def eval_hybrid(df_input, soft_col, penalty_weight=0.3):
                    df_curr = df_input.copy()
                    u_norm = get_safe_unorm(df_curr, soft_col, penalty_weight=penalty_weight)
                    df_curr['Calib_Score'] = df_curr['Pred_Score'] * (1.0 - u_norm)
                    return get_top_k_precision_fixed(df_curr, 'Calib_Score', global_gt_set, k=target_k)

                base_results = {
                    'Original(No Coll Mask)': get_top_k_precision_fixed(df_obj, 'Pred_Score', global_gt_set, k=target_k),
                    'Coll_Hard_Only': get_top_k_precision_fixed(df_base, 'Pred_Score', global_gt_set, k=target_k)
                }
                
                for p in penalty_list:
                    p_str = f"p{p}"
                    results_p = {
                        'Coll_H -> S(Epi)': eval_hybrid(df_base, soft_col='Epistemic', penalty_weight=p),
                        'Coll_H -> S(Ale)': eval_hybrid(df_base, soft_col='Aleatoric', penalty_weight=p),
                        'Coll_H -> S(Tot)': eval_hybrid(df_base, soft_col='Total', penalty_weight=p),
                    }
                    results_p.update(base_results)

                    for method_name, val in results_p.items():
                        all_anno_results.append({
                            'Scene': scene_idx, 'Anno': anno_idx, 
                            'Method': method_name, 'Penalty': p_str, 'Precision': val
                        })
                # ==========================================
                # 🚨 여기까지 복구 완료
                # ==========================================
                # ==========================================
                # 💡 여기부터: 보정 효과(Calibration) 비교 시각화 코드 추가
                # ==========================================
                # 1. Total Uncertainty Min-Max 정규화 (0 ~ 1)
                tot_min, tot_max = tot_b.min(), tot_b.max()
                if tot_max > tot_min:
                    u_norm = (tot_b - tot_min) / (tot_max - tot_min)
                else:
                    u_norm = np.zeros_like(tot_b)
                
                # 2. 보정 점수 계산
                penalty_weight = 0.3
                
                # Effect 1: Score * (1 - 0.3 * uncertainty)
                calib_score_1 = pred_b_vis * (1.0 - penalty_weight * u_norm)
                
                # Effect 2: Effect 1 적용 후, 원래 점수가 0인 애들만 + (1 - 0.3 * uncertainty)
                # (네트워크 출력 특성상 정확히 0.0이 아닐 수 있으므로 1e-4 이하를 0으로 간주)
                calib_score_2 = calib_score_1.copy()
                zero_mask = (pred_b_vis <= 1e-4)
                calib_score_2[zero_mask] +=  u_norm[zero_mask]*0.5

                # 3. 보정 효과 시각화 피규어 생성
                fig_calib, axes_calib = plt.subplots(1, 3, figsize=(22, 6))
                
                def plot_calib_scatter(ax, pred, gt, c_val, mask_safe, mask_coll, title):
                    # 안전한 포인트 (O 마커) - x축: pred, y축: gt
                    sc = ax.scatter(pred[mask_safe], gt[mask_safe], c=c_val[mask_safe], cmap='viridis', 
                                    marker='o', s=15, alpha=0.6, label='Safe',
                                    vmin=c_val.min(), vmax=c_val.max())
                    # 충돌 포인트 (X 마커) - x축: pred, y축: gt
                    ax.scatter(pred[mask_coll], gt[mask_coll], c=c_val[mask_coll], cmap='viridis', 
                               marker='x', s=30, alpha=0.9, label='Collision',
                               vmin=c_val.min(), vmax=c_val.max())
                    
                    ax.set_xlabel('Predicted Score', fontsize=12)
                    ax.set_ylabel('GT Score (Actual)', fontsize=12)
                    ax.set_title(title, fontsize=14, fontweight='bold')
                    
                    lims = [
                        np.min([ax.get_xlim(), ax.get_ylim()]),  
                        np.max([ax.get_xlim(), ax.get_ylim()]),  
                    ]
                    ax.plot(lims, lims, 'k--', alpha=0.3, zorder=0, label='Ideal (y=x)')
                    ax.legend(loc='upper left')
                    
                    cbar = fig_calib.colorbar(sc, ax=ax)
                    cbar.set_label('Total Uncertainty (Raw)', rotation=270, labelpad=15)

                # 첫 번째 칸: 원본 점수 (비교용) - Pred를 먼저 전달, GT를 뒤에 전달
                plot_calib_scatter(axes_calib[0], pred_b_vis, gt_b, tot_b, gt_safe_mask, gt_coll_mask, 
                                   'Original Score')
                
                # 두 번째 칸: Effect 1 - Pred 자리에 calib_score_1 전달
                plot_calib_scatter(axes_calib[1], calib_score_1, gt_b, tot_b, gt_safe_mask, gt_coll_mask, 
                                   'Effect 1: Score * (1 - 0.3*Unc)')
                
                # 세 번째 칸: Effect 2 - Pred 자리에 calib_score_2 전달
                plot_calib_scatter(axes_calib[2], calib_score_2, gt_b, tot_b, gt_safe_mask, gt_coll_mask, 
                                   'Effect 2: Effect 1 + Zero Boost')
                
                plt.tight_layout()
                save_name_calib = f'scene_{scene_idx:03d}_anno_{anno_idx:03d}_chunk_{start_idx}_obj_{b}_calib.png'
                plt.savefig(os.path.join(vis_save_path, save_name_calib), dpi=150, facecolor='white')
                plt.close(fig_calib)
                # ==========================================
                # 💡 여기까지: 보정 효과 시각화 코드 끝
                # =========================================
                # ==========================================
                # 💡 여기부터: 시각화 대신 현재 물체의 AP 표(Table) 출력
                # ==========================================
                # 1. Total Uncertainty Min-Max 정규화 (0 ~ 1)
                tot_min, tot_max = tot_b.min(), tot_b.max()
                if tot_max > tot_min:
                    u_norm = (tot_b - tot_min) / (tot_max - tot_min)
                else:
                    u_norm = np.zeros_like(tot_b)
                
                # 2. 보정 점수 계산
                penalty_weight = 0.3
                
                # Effect 1: Score * (1 - 0.3 * uncertainty)
                calib_score_1 = pred_b_vis * (1.0 - penalty_weight * u_norm)
                
                # Effect 2: Effect 1 적용 후, 원래 점수가 0인 애들만 + uncertainty
                calib_score_2 = calib_score_1.copy()
                zero_mask = (pred_b_vis <= 1e-4)
                calib_score_2[zero_mask] += u_norm[zero_mask]

                # 3. 현재 물체의 데이터프레임에 보정 점수 추가 및 AP 계산
                df_curr_obj = df_obj.copy()
                df_curr_obj['Calib_Score_1'] = calib_score_1
                df_curr_obj['Calib_Score_2'] = calib_score_2

                ap_original = get_top_k_precision_fixed(df_curr_obj, 'Pred_Score', global_gt_set, k=target_k)
                ap_effect1 = get_top_k_precision_fixed(df_curr_obj, 'Calib_Score_1', global_gt_set, k=target_k)
                ap_effect2 = get_top_k_precision_fixed(df_curr_obj, 'Calib_Score_2', global_gt_set, k=target_k)

                # 4. 터미널에 깔끔하게 표 형태로 출력
                print(f"\n[ Scene {scene_idx:03d} | Anno {anno_idx:03d} | Chunk {start_idx} | Obj {b} ]")
                obj_ap_df = pd.DataFrame({
                    'Method': ['Original', 'Effect 1 (Penalty)', 'Effect 2 (+Zero Boost)'],
                    'AP@50': [ap_original, ap_effect1, ap_effect2]
                })
                print(obj_ap_df.to_string(index=False))
                print("-" * 55)
                
                # (선택사항) 최종 통계용 글로벌 리스트에도 이 결과 추가
                all_anno_results.append({'Scene': scene_idx, 'Anno': anno_idx, 'Chunk': start_idx, 'Obj_Idx': b, 'Method': 'Effect 1 (0.3)', 'Penalty': 'p0.3', 'Precision': ap_effect1})
                all_anno_results.append({'Scene': scene_idx, 'Anno': anno_idx, 'Chunk': start_idx, 'Obj_Idx': b, 'Method': 'Effect 2 (Zero Boost)', 'Penalty': 'p0.3', 'Precision': ap_effect2})
                # ==========================================
                # 💡 여기까지: 표 출력 코드 끝
                # ==========================================

    return pd.DataFrame(all_anno_results)


if __name__ == "__main__":
    valid_data = PT_dataset(dataset_root, split=split, camera='realsense', use_color=False)

    if split == 'test': scene_list = list(range(100, 190))
    elif split == 'test_seen': scene_list = list(range(100, 130))
    elif split == 'test_similar': scene_list = list(range(130, 160))
    elif split == 'test_novel': scene_list = list(range(160, 190))
    else: exit(1)

    final_dfs = []
    for scene_idx in scene_list:
        print(f"Processing scene {scene_idx}...")
        scene_data = data_analyze(scene_idx, valid_data)
        if not scene_data.empty:
            scene_ap = scene_data.groupby(['Method', 'Penalty'])['Precision'].mean().reset_index()
            scene_ap['Scene_ID'] = scene_idx
            final_dfs.append(scene_ap)

    if final_dfs:
        global_df = pd.concat(final_dfs, ignore_index=True)
        
        for p_val in global_df['Penalty'].unique():
            penalty_df = global_df[global_df['Penalty'] == p_val]
            
            # 최종 결과 요약 출력
            final_ap_summary = penalty_df.groupby('Method')['Precision'].mean().sort_values(ascending=False).reset_index()
            final_ap_summary.columns = ['Method', f'mAP (Penalty={p_val})']
            
            print("\n" + "="*50)
            print(f" FINAL RESULTS (Penalty: {p_val})")
            print("="*50)
            print(final_ap_summary.to_string(index=False))
            print("="*50)
            
        print(f"\n✅ 3D 포인트 클라우드 시각화 이미지가 [{vis_save_path}] 폴더에 저장되었습니다.")