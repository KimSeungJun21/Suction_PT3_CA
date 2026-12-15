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
parser.add_argument('--dump_dir', default='figue_evidence_another', help='where to save')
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
os.makedirs(dump_dir, exist_ok=True)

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


##########
TOTAL_SCENE_NUM = 190
from tqdm import tqdm
import open3d as o3d
import seaborn as sns
import pandas as pd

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
    analysis_save_path = os.path.join(dump_dir, 'summary_analysis')
    os.makedirs(analysis_save_path, exist_ok=True)
    
    target_k = 50
    penalty_list = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7]
    
    for anno_idx in tqdm(range(256), desc=f"Scene {scene_idx}", leave=False):
        samples, _, _ = valid_data.analyze_data(scene_idx, anno_idx)
        
        if len(samples) == 0:
            continue
            
        chunk_size = 4
        
        for start_idx, chunk in enumerate(chunk_list(samples, chunk_size)):
            batch_data = unified_collate_fn(chunk)
            batch = to_device(batch_data, device)
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
            
            seal = label['seal_score'].float().to(device)
            wrench = label['wrench_score'].float().to(device)
            coll = label.get('collision', torch.zeros_like(seal)).float().to(device)
            gt_score_raw = (seal * wrench)
            
            with torch.no_grad():
                # 💡 [수정됨] pred_collision_logit도 함께 반환받도록 수정
                pred_logit, pred_collision_logit = net(batch, pick_feature)

            units = pred_logit.shape[-1] // 4
            gamma, v, alpha, beta = torch.split(pred_logit, units, dim=-1)
            eps = 1e-6
            
            # 💡 [수정됨] Soft Collision 반영: (1 - collision_prob) 곱하기
            collision_prob = torch.sigmoid(pred_collision_logit)
            
            # 원본 코드에 /10.0 스케일링이 필요하다면 `(gamma.squeeze(-1) / 10.0)` 형태로 사용하세요.
            # 여기서는 전달해주신 코드 기준인 `gamma.squeeze(-1)`을 사용합니다.
            gamma_raw = gamma.squeeze(-1) * (1.0 - collision_prob.squeeze(-1))
            
            # Uncertainty 보정용 변수들은 기존과 완벽히 동일하게 계산됨
            ale_raw = beta / (alpha - 1 + eps)
            epi_raw = beta / (v * (alpha - 1 + eps) + eps)
            
            B = gamma_raw.shape[0] 
            
            for b in range(B):
                pred_b = gamma_raw[b].detach().cpu().numpy().flatten()
                epi_b = epi_raw[b].detach().cpu().numpy().flatten()
                ale_b = ale_raw[b].detach().cpu().numpy().flatten()
                tot_b = epi_b + ale_b  
                gt_b = gt_score_raw[b].detach().cpu().numpy().flatten()
                coll_b = coll[b].detach().cpu().numpy().flatten()
                
                df_obj = pd.DataFrame({
                    'Pred_Score': pred_b, # 이미 Soft Collision이 반영된 점수가 들어감
                    'Epistemic': epi_b,
                    'Aleatoric': ale_b,
                    'Total': tot_b,      
                    'GT_Score': gt_b,
                    'Collision': coll_b
                })
                
                if len(df_obj) < target_k:
                    continue
                    
                df_obj['GT_Safe'] = df_obj['GT_Score'] * (1 - df_obj['Collision'])
                global_gt_set = set(df_obj.nlargest(target_k, 'GT_Safe').index)
                
                df_base = df_obj[df_obj['Pred_Score'] >= 0.05].copy()
                if len(df_base) < target_k:
                    df_base = df_obj.copy()

                def eval_hybrid(df_input, soft_col, hard_col, order='H->S', penalty_weight=0.3):
                    df_curr = df_input.copy()
                    target_score = 'Pred_Score'
                    
                    if order == 'H->S':
                        if hard_col is not None:
                            thresh = df_curr[hard_col].quantile(0.90)
                            df_curr = df_curr[df_curr[hard_col] <= thresh]
                        if len(df_curr) < target_k: return 0.0
                        
                        if soft_col is not None:
                            u_norm = get_safe_unorm(df_curr, soft_col, penalty_weight=penalty_weight)
                            df_curr['Calib_Score'] = df_curr['Pred_Score'] * (1.0 - u_norm)
                            target_score = 'Calib_Score'
                            
                    elif order == 'S->H':
                        if soft_col is not None:
                            u_norm = get_safe_unorm(df_curr, soft_col, penalty_weight=penalty_weight)
                            df_curr['Calib_Score'] = df_curr['Pred_Score'] * (1.0 - u_norm)
                            target_score = 'Calib_Score'
                            
                        if hard_col is not None:
                            thresh = df_curr[hard_col].quantile(0.90)
                            df_curr = df_curr[df_curr[hard_col] <= thresh]
                        if len(df_curr) < target_k: return 0.0

                    return get_top_k_precision_fixed(df_curr, target_score, global_gt_set, k=target_k)

                def eval_soft_soft(df_input, col1, col2, penalty_weight=0.3):
                    df_curr = df_input.copy()
                    u_norm1 = get_safe_unorm(df_curr, col1, penalty_weight=penalty_weight)
                    u_norm2 = get_safe_unorm(df_curr, col2, penalty_weight=penalty_weight)
                    df_curr['Calib_Score'] = df_curr['Pred_Score'] * (1.0 - u_norm1) * (1.0 - u_norm2)
                    return get_top_k_precision_fixed(df_curr, 'Calib_Score', global_gt_set, k=target_k)
                
                # 원본 및 하드 필터링 (패널티와 무관, 비교용으로 공통으로 들어감)
                base_results = {
                    'Original': get_top_k_precision_fixed(df_obj, 'Pred_Score', global_gt_set, k=target_k),
                    'Hard(Epi)': eval_hybrid(df_base, soft_col=None, hard_col='Epistemic'),
                    'Hard(Ale)': eval_hybrid(df_base, soft_col=None, hard_col='Aleatoric'),
                    'Hard(Total)': eval_hybrid(df_base, soft_col=None, hard_col='Total')
                }
                
                # 지정된 Penalty 리스트 순회
                for p in penalty_list:
                    p_str = f"p{p}"
                    
                    results_p = {
                        'Soft(Epi)': eval_hybrid(df_base, soft_col='Epistemic', hard_col=None, penalty_weight=p),
                        'Soft(Ale)': eval_hybrid(df_base, soft_col='Aleatoric', hard_col=None, penalty_weight=p),
                        'Soft(Total)': eval_hybrid(df_base, soft_col='Total', hard_col=None, penalty_weight=p),
                        
                        'H(Epi)->S(Ale)': eval_hybrid(df_base, 'Aleatoric', 'Epistemic', order='H->S', penalty_weight=p),
                        'H(Ale)->S(Epi)': eval_hybrid(df_base, 'Epistemic', 'Aleatoric', order='H->S', penalty_weight=p),
                        'H(Tot)->S(Tot)': eval_hybrid(df_base, 'Total', 'Total', order='H->S', penalty_weight=p),
                        
                        'S(Ale)->H(Epi)': eval_hybrid(df_base, 'Aleatoric', 'Epistemic', order='S->H', penalty_weight=p),
                        'S(Epi)->H(Ale)': eval_hybrid(df_base, 'Epistemic', 'Aleatoric', order='S->H', penalty_weight=p),
                        'S(Tot)->H(Tot)': eval_hybrid(df_base, 'Total', 'Total', order='S->H', penalty_weight=p),
                        
                        'S(Ale)+S(Epi)': eval_soft_soft(df_base, 'Aleatoric', 'Epistemic', penalty_weight=p)
                    }
                    
                    # Original과 Hard 결과도 함께 넣어서 기록
                    results_p.update(base_results)

                    for method_name, val in results_p.items():
                        all_anno_results.append({
                            'Scene': scene_idx, 
                            'Anno': anno_idx, 
                            'Method': method_name,
                            'Penalty': p_str,
                            'Precision': val
                        })

    final_df = pd.DataFrame(all_anno_results)
    
    # 💡 [수정됨] 패널티별로 Scene 막대그래프를 각각 개별 파일로 저장
    if not final_df.empty:
        for p_val in final_df['Penalty'].unique():
            df_for_plot = final_df[final_df['Penalty'] == p_val]
            
            plt.figure(figsize=(18, 8))
            ax = sns.barplot(data=df_for_plot, x='Method', y='Precision', palette='Set2', capsize=.1, errorbar='sd')
            for container in ax.containers: 
                ax.bar_label(container, fmt='%.3f', padding=3, fontweight='bold', fontsize=9)
            plt.title(f'Scene {scene_idx} Performance (Penalty={p_val})', fontsize=16)
            plt.xticks(rotation=45, ha='right', fontsize=10)
            plt.tight_layout()
            plt.savefig(os.path.join(analysis_save_path, f'scene_{scene_idx:03d}_summary_{p_val}.png'), dpi=150)
            plt.close()

    return final_df



if __name__ == "__main__":
    scene_list = []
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

    # 💡 [수정됨] 패널티별로 통합 분석 및 개별 표/이미지 저장
    if final_dfs:
        global_df = pd.concat(final_dfs, ignore_index=True)
        
        # 각 패널티(p0.1, p0.2 ...)별로 순회하며 따로 저장
        for p_val in global_df['Penalty'].unique():
            penalty_df = global_df[global_df['Penalty'] == p_val]
            
            # --- 개별 패널티에 대한 AP 추이 선 그래프 ---
            plt.figure(figsize=(18, 7))
            sns.lineplot(data=penalty_df, x='Scene_ID', y='Precision', hue='Method', marker='o', palette='Paired')
            plt.title(f'Global Performance Trend ({split}) - Penalty: {p_val}', fontsize=16)
            plt.grid(True, alpha=0.3)
            plt.ylim(-0.05, 1.05)
            plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0.)
            plt.tight_layout()
            global_trend_path = os.path.join(dump_dir, 'summary_analysis', f'global_scene_trend_{p_val}.png')
            plt.savefig(global_trend_path, dpi=150)
            plt.close()

            # --- 최종 결과 요약 및 표 시각화 (기존 방식 그대로) ---
            final_ap_summary = penalty_df.groupby('Method')['Precision'].mean().sort_values(ascending=False).reset_index()
            final_ap_summary.columns = ['Method', f'mAP (Penalty={p_val})']
            
            print("\n" + "="*50)
            print(f" FINAL HYBRID EVALUATION RESULTS (Penalty: {p_val})")
            print("="*50)
            print(final_ap_summary.to_string(index=False))
            print("="*50)

            fig, ax = plt.subplots(figsize=(9, 7))
            ax.axis('off')
            tbl = ax.table(cellText=final_ap_summary.values, colLabels=final_ap_summary.columns, 
                           cellLoc='center', loc='center', colColours=["#f2f2f2"]*2)
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(11)
            tbl.scale(1.2, 1.8)
            plt.title(f'Final mAP Summary ({split}, Penalty: {p_val})', fontsize=15, pad=20)
            table_path = os.path.join(dump_dir, 'summary_analysis', f'final_ap_table_{p_val}.png')
            plt.savefig(table_path, bbox_inches='tight', dpi=150)
            plt.close()
            
        print(f"✅ 완료! 패널티별로 개별 이미지(표, 그래프)가 {os.path.join(dump_dir, 'summary_analysis')}에 저장되었습니다.")