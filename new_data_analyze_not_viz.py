import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import scipy.io as scio
import time
import pickle
from pathlib import Path
from tqdm import tqdm
import seaborn as sns
import matplotlib.pyplot as plt
import random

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

########## 평가 및 보정 함수들 ##########

def get_safe_unorm(df_curr, col, penalty_weight=0.2):
    clip_max = df_curr[col].quantile(0.95)
    clipped_s = df_curr[col].clip(upper=clip_max)
    
    c_min, c_max = clipped_s.min(), clipped_s.max()
    if c_max > c_min:
        u_norm = (clipped_s - c_min) / (c_max - c_min)
        return u_norm * penalty_weight 
    return pd.Series(0.0, index=df_curr.index)

def apply_scoring(df_input, soft_col=None, hard_col=None, order='H->S'):
    df_curr = df_input.copy()
    df_curr['Final_Score'] = df_curr['Pred_Score']
    
    if order == 'H->S':
        if hard_col is not None:
            thresh = df_curr[hard_col].quantile(0.90)
            df_curr = df_curr[df_curr[hard_col] <= thresh]
        if soft_col is not None and len(df_curr) > 0:
            u_norm = get_safe_unorm(df_curr, soft_col, penalty_weight=0.3)
            df_curr['Final_Score'] = df_curr['Pred_Score'] * (1.0 - u_norm)
            
    elif order == 'S->H':
        if soft_col is not None and len(df_curr) > 0:
            u_norm = get_safe_unorm(df_curr, soft_col, penalty_weight=0.3)
            df_curr['Final_Score'] = df_curr['Pred_Score'] * (1.0 - u_norm)
        if hard_col is not None and len(df_curr) > 0:
            thresh = df_curr[hard_col].quantile(0.90)
            df_curr = df_curr[df_curr[hard_col] <= thresh]
            
    return df_curr

def apply_soft_soft(df_input, col1, col2):
    df_curr = df_input.copy()
    u_norm1 = get_safe_unorm(df_curr, col1, penalty_weight=0.3)
    u_norm2 = get_safe_unorm(df_curr, col2, penalty_weight=0.3)
    df_curr['Final_Score'] = df_curr['Pred_Score'] * (1.0 - u_norm1) * (1.0 - u_norm2)
    return df_curr

########## 메인 데이터 분석 로직 ##########

def data_analyze(scene_idx, valid_data):
    all_anno_results = []
    analysis_save_path = os.path.join(dump_dir, 'summary_analysis')
    os.makedirs(analysis_save_path, exist_ok=True)
    
    # 💡 [핵심 변경 사항] 로컬(물체당) 개수와 글로벌(최종) 개수를 분리했습니다.
    local_k = 10   # 각 물체(Crop)에서 대표로 뽑을 점의 개수
    global_k = 50  # 씬(Scene) 전체에서 최종 평가할 정답 개수
    
    # 평가할 모든 방법론 리스트
    method_configs = {
        'Original': ('orig', None, None, None),
        'Soft(Epi)': ('hybrid', 'Epistemic', None, 'H->S'),
        'Soft(Ale)': ('hybrid', 'Aleatoric', None, 'H->S'),
        'Hard(Epi)': ('hybrid', None, 'Epistemic', 'H->S'),
        'Hard(Ale)': ('hybrid', None, 'Aleatoric', 'H->S'),
        'H(Epi)->S(Ale)': ('hybrid', 'Aleatoric', 'Epistemic', 'H->S'),
        'H(Ale)->S(Epi)': ('hybrid', 'Epistemic', 'Aleatoric', 'H->S'),
        'H(Epi)->S(Epi)': ('hybrid', 'Epistemic', 'Epistemic', 'H->S'),
        'H(Ale)->S(Ale)': ('hybrid', 'Aleatoric', 'Aleatoric', 'H->S'),
        'S(Ale)->H(Epi)': ('hybrid', 'Aleatoric', 'Epistemic', 'S->H'),
        'S(Epi)->H(Ale)': ('hybrid', 'Epistemic', 'Aleatoric', 'S->H'),
        'S(Epi)->H(Epi)': ('hybrid', 'Epistemic', 'Epistemic', 'S->H'),
        'S(Ale)->H(Ale)': ('hybrid', 'Aleatoric', 'Aleatoric', 'S->H'),
        'S(Ale)+S(Epi)': ('soft_soft', 'Aleatoric', 'Epistemic', None)
    }
    
    for anno_idx in tqdm(range(256), desc=f"Scene {scene_idx}", leave=False):
        samples, _, _ = valid_data.analyze_data(scene_idx, anno_idx)
        if len(samples) == 0: continue
            
        chunk_size = 4
        global_point_id = 0 
        all_gt_safe = [] 
        
        # 각 뷰(Annotation)마다 방법론별 후보군을 모을 바구니 초기화
        method_candidates = {m: [] for m in method_configs.keys()}
        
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
                pred_logit = net(batch, pick_feature)

            units = pred_logit.shape[-1] // 4
            gamma, v, alpha, beta = torch.split(pred_logit, units, dim=-1)
            eps = 1e-6
            
            gamma_raw = gamma.squeeze(-1)
            ale_raw = beta / (alpha - 1 + eps)
            epi_raw = beta / (v * (alpha - 1 + eps) + eps)
            
            B = gamma_raw.shape[0] 
            
            for b in range(B):
                pred_b = gamma_raw[b].detach().cpu().numpy().flatten()
                epi_b = epi_raw[b].detach().cpu().numpy().flatten()
                ale_b = ale_raw[b].detach().cpu().numpy().flatten()
                gt_b = gt_score_raw[b].detach().cpu().numpy().flatten()
                coll_b = coll[b].detach().cpu().numpy().flatten()
                
                # 점마다 고유 ID 부여
                num_pts = len(pred_b)
                point_ids = np.arange(global_point_id, global_point_id + num_pts)
                global_point_id += num_pts
                
                df_obj = pd.DataFrame({
                    'Point_ID': point_ids,
                    'Pred_Score': pred_b,
                    'Epistemic': epi_b,
                    'Aleatoric': ale_b,
                    'GT_Score': gt_b,
                    'Collision': coll_b
                })
                df_obj['GT_Safe'] = df_obj['GT_Score'] * (1 - df_obj['Collision'])
                
                # 진짜 정답 보존
                all_gt_safe.append(df_obj[['Point_ID', 'GT_Safe']])
                
                # =========================================================
                # 전체 점을 대상으로 보정을 먼저 수행!
                # =========================================================
                for m_name, config in method_configs.items():
                    m_type, col1, col2, order = config
                    
                    if m_type == 'orig':
                        df_res = df_obj.copy() 
                        df_res['Final_Score'] = df_res['Pred_Score']
                    elif m_type == 'hybrid':
                        df_res = apply_scoring(df_obj, soft_col=col1, hard_col=col2, order=order)
                    elif m_type == 'soft_soft':
                        df_res = apply_soft_soft(df_obj, col1, col2)
                        
                    # 💡 보정이 완료된 점수를 기준으로 '물체(Crop)당 최정예 10명'만 선발!
                    if len(df_res) > local_k:
                        df_res = df_res.nlargest(local_k, 'Final_Score')
                        
                    method_candidates[m_name].append(df_res)

        # =========================================================
        # [단계 4] 뷰(Global) 전체에서 최종 Top-50 추출 및 평가
        # =========================================================
        if not all_gt_safe:
            continue
            
        # 1. 씬 전체 GT 통합 및 '글로벌 Top 50 정답(Set)' 도출
        df_global_gt = pd.concat(all_gt_safe, ignore_index=True)
        # GT를 뽑을 때는 씬 전체 기준이니까 global_k(50개)를 유지합니다.
        global_gt_set = set(df_global_gt.nlargest(global_k, 'GT_Safe')['Point_ID'])
        if len(global_gt_set) == 0: continue
        
        # 2. 방법론별로 글로벌 Top 50 추출 후 Precision 계산
        for m_name, cand_list in method_candidates.items():
            if not cand_list: continue
            
            # 각 물체에서 10개씩 살아남은 애들을 한데 모음 (후보군 풀 형성)
            df_global_cand = pd.concat(cand_list, ignore_index=True)
            
            # 씬 전체를 통틀어 'Final_Score' 기준으로 최종 50개 선발
            if len(df_global_cand) > global_k:
                df_final_50 = df_global_cand.nlargest(global_k, 'Final_Score')
            else:
                df_final_50 = df_global_cand
                
            # Point_ID 교집합으로 Precision 계산 (글로벌 K 50 기준)
            pred_set = set(df_final_50['Point_ID'])
            precision = len(pred_set.intersection(global_gt_set)) / global_k
            
            all_anno_results.append({
                'Scene': scene_idx,
                'Anno': anno_idx,
                'Method': m_name,
                'Precision': precision
            })

    # --- 시각화 (Scene 단위) ---
    final_df = pd.DataFrame(all_anno_results)
    
    if not final_df.empty:
        plt.figure(figsize=(18, 8))
        ax = sns.barplot(data=final_df, x='Method', y='Precision', palette='Set2', capsize=.1, errorbar='sd')
        for container in ax.containers: 
            ax.bar_label(container, fmt='%.3f', padding=3, fontweight='bold', fontsize=9)
        plt.title(f'Scene {scene_idx} Performance (Calibrate First -> Local Top10 -> Global Top50)', fontsize=15)
        plt.xticks(rotation=30, ha='right', fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(analysis_save_path, f'scene_{scene_idx:03d}_summary.png'), dpi=150)
        plt.close()

    return final_df


if __name__ == "__main__":
    scene_list = []
    valid_data=PT_dataset(dataset_root,split=split,camera='realsense', use_color=False)

    if split == 'test': scene_list = list(range(100, 190))
    elif split == 'test_seen': scene_list = list(range(100, 130))
    elif split == 'test_similar': scene_list = list(range(130, 160))
    elif split == 'test_novel': scene_list = list(range(160, 190))
    else: exit(1)

    final_dfs = []
    for scene_idx in scene_list:
        print(f"Processing scene {scene_idx}...")
        scene_data = data_analyze(scene_idx,valid_data)
        if not scene_data.empty:
            scene_ap = scene_data.groupby('Method')['Precision'].mean().reset_index()
            scene_ap['Scene_ID'] = scene_idx
            final_dfs.append(scene_ap)

    # --- 전체 Scene에 대한 AP 추이 ---
    if final_dfs:
        global_df = pd.concat(final_dfs, ignore_index=True)
        plt.figure(figsize=(18, 7))
        sns.lineplot(data=global_df, x='Scene_ID', y='Precision', hue='Method', marker='o', palette='Paired')
        plt.title(f'Global Performance Trend: Object-to-Global NMS Pipeline (Local K=10, Global K=50)', fontsize=16)
        plt.grid(True, alpha=0.3); plt.ylim(-0.05, 1.05)
        plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout()
        global_trend_path = os.path.join(dump_dir, 'summary_analysis', 'global_scene_trend.png')
        plt.savefig(global_trend_path, dpi=150); plt.close()

        # --- 최종 결과 요약 및 표 시각화 ---
        final_ap_summary = global_df.groupby('Method')['Precision'].mean().sort_values(ascending=False).reset_index()
        final_ap_summary.columns = ['Method', 'mAP (Mean of Scenes)']
        print("\n" + "="*50)
        print(f" FINAL GLOBAL NMS EVALUATION RESULTS (Split: {split})")
        print("="*50)
        print(final_ap_summary.to_string(index=False))
        print("="*50)

        fig, ax = plt.subplots(figsize=(9, 7))
        ax.axis('off')
        tbl = ax.table(cellText=final_ap_summary.values, colLabels=final_ap_summary.columns, 
                       cellLoc='center', loc='center', colColours=["#f2f2f2"]*2)
        tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.2, 1.8)
        plt.title(f'Final mAP Summary ({split})', fontsize=15, pad=20)
        table_path = os.path.join(dump_dir, 'summary_analysis', 'final_ap_table.png')
        plt.savefig(table_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        print(f"✅ 완료! 표 이미지는 {table_path}에 저장되었습니다.")