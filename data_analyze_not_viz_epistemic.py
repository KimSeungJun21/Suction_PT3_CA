import os
import sys
print("현재 인터프리터 경로:", sys.executable)
import argparse
import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import random
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

# --- 경로 및 환경 설정 ---
current_file_path = Path(__file__).resolve()
work_path = str(current_file_path.parent.parent)
sys.path.insert(0, work_path)

# Pointcept 라이브러리 경로 설정
pointcept_path = os.environ.get('POINTCEPT_PATH', None)
if pointcept_path is None:
    pointcept_path = "/home/kimseungjun/task/PointTransformer/Pointcept"

if os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
else:
    print(f"Warning: Pointcept path not found: {pointcept_path}")

from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(0)

####
scene_ap_dict = {
    100: 0.328760, 
    101: 0.398267 , 
    102: 0.394137, 
    103: 0.295181,
    104: 0.488647,
    105: 0.275923,
    106: 0.634149,
    107: 0.330153,
    108: 0.424149,
    109: 0.443898,
    110: 0.328274,
    111: 0.444841 ,
    112: 0.407149,
    113: 0.553947,
    114: 0.348750,
    115: 0.367543,
    116: 0.409228,
    117: 0.245929,
    118: 0.475829,
    119: 0.466716,
    120: 0.391305,
    121: 0.524004,
    122: 0.389145,
    123: 0.313190,
    124: 0.352654,
    125: 0.338064,
    126: 0.362096,
    127: 0.152894,
    128: 0.362478, 
    129: 0.498870,
    130: 0.298960,
    131: 0.366729,
    132: 0.464846,
    133: 0.371680,
    134: 0.451909,
    135: 0.416046,
    136: 0.626527,
    137: 0.438198,
    138: 0.601098,
    139: 0.454868,
    140: 0.412173,
    141: 0.514422,
    142: 0.392785,
    143: 0.438069,
    144: 0.437329,
    145: 0.315707,
    146: 0.589611,
    147: 0.261628,
    148: 0.507724,
    149: 0.508355,
    150: 0.260557,
    151: 0.420057,
    152: 0.718285,
    153: 0.361874,
    154: 0.587079,
    155: 0.497581,
    156: 0.534977,
    157: 0.251286,
    158: 0.168300,
    159: 0.196067,
    160: 0.046693,
    161: 0.032247,
    162: 0.108727,
    163: 0.116175 ,
    164: 0.166339,
    165: 0.113388,
    166: 0.211549,
    167: 0.077495,
    168: 0.052048,
    169: 0.060572,
    170: 0.070673,
    171: 0.055891,
    172: 0.090727,
    173: 0.075498,
    174: 0.062542,
    175: 0.109439,
    176: 0.039661,
    177: 0.102367,
    178: 0.019670,
    179: 0.009793,
    180: 0.023151,
    181: 0.057265,
    182: 0.064044,
    183: 0.079328,
    184: 0.087459,
    185: 0.078452,
    186: 0.103184,
    187: 0.024364,
    188: 0.266940,
    189: 0.529667
}
####


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
default_path = os.path.join(BASE_DIR, 'runs_PT', 'latest_model.pth')

# --- 파라미터 설정 ---
parser = argparse.ArgumentParser()
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default=default_path, help='path to checkpoint')
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/data/graspnet_data/suctionnet')
cfgs = parser.parse_args()

device = torch.device(f"cuda:{cfgs.gpu_id}" if torch.cuda.is_available() else "cpu")

# 결과 저장 폴더 생성
dump_dir = os.path.join('experiment', 'epistemic_domain_trend')
os.makedirs(dump_dir, exist_ok=True)

# --- 모델 로드 ---
net = PTCrossATT(hidden_dim=512, nhead=4).to(device)
if os.path.exists(cfgs.checkpoint_path):
    checkpoint = torch.load(cfgs.checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    net.load_state_dict(state_dict)
    print(f"✅ Model loaded: {cfgs.checkpoint_path}")
else:
    print(f"⚠️ Warning: Checkpoint not found at {cfgs.checkpoint_path}")
net.eval()

# --- 유틸리티 함수 ---
def to_device(data, device):
    if isinstance(data, torch.Tensor): return data.to(device)
    if isinstance(data, dict): return {k: to_device(v, device) for k, v in data.items()}
    if isinstance(data, list): return [to_device(d, device) for d in data]
    return data

def chunk_list(lst, chunk_size):
    for i in range(0, len(lst), chunk_size):
        yield lst[i:i + chunk_size]

class SceneViewDataset(Dataset):
    def __init__(self, pt_dataset, scene_idx):
        self.pt_dataset = pt_dataset
        self.scene_idx = scene_idx

    def __len__(self):
        return 256 # 한 씬당 256개의 Annotation(뷰)

    def __getitem__(self, anno_idx):
        # 디스크에서 파일(.npz, .ply 등)을 읽어오는 무거운 작업이 여기서 수행됨
        samples, _, _ = self.pt_dataset.analyze_data(self.scene_idx, anno_idx)
        seal_labels = [s[1]['seal_score'] for s in samples]

        # 여러 라벨을 딕셔너리 형태로 묶어서 관리하고 싶을 때
        # 텐서 변환 작업을 워커 프로세스에서 미리 수행
        labels = {
            "seal": torch.tensor(np.array([s[1]['seal_score'] for s in samples]), dtype=torch.float32),
            "wrench": torch.tensor(np.array([s[1]['wrench_score'] for s in samples]), dtype=torch.float32),
            "collision": torch.tensor(np.array([s[1]['collision'] for s in samples]), dtype=torch.float32)
        }
        return samples, labels
    


def calculate_overall_ap(df_pred, score_col, seal_col, wrench_col, collision_col):
    if len(df_pred) == 0:
        return 0.0, [0.0]*10

    # 예측 점수(pred_score) 기준으로 내림차순 정렬
    df_sorted = df_pred.sort_values(by=score_col, ascending=False)
    
    # 💡 [수정됨] GT Suction Score 정석 계산: seal * wrench
    # collision_col이 0(충돌 없음)이면 True(1)로 곱해지고, 1(충돌 있음)이면 0이 되어 GT는 0점이 됨
    gt_score = df_sorted[seal_col] * df_sorted[wrench_col] * (df_sorted[collision_col] == 0)
    
    ap_per_threshold = []
    thresholds = np.arange(0.1, 1.1, 0.1) 

    for tau in thresholds:
        # 💡 [수정됨] 최종 GT Score가 tau 이상인 것만 성공(True Positive)으로 간주
        is_success = (gt_score >= tau).values
        
        if not np.any(is_success):
            ap_per_threshold.append(0.0)
            continue

        tp_cum = np.cumsum(is_success)
        precision_at_i = tp_cum / np.arange(1, len(is_success) + 1)
        ap_tau = np.sum(precision_at_i * is_success) / np.sum(is_success)
        ap_per_threshold.append(ap_tau)

    overall_ap = np.mean(ap_per_threshold)
    return overall_ap, ap_per_threshold


# --- 핵심 로직: 씬별 통계 수집 (Annotation/Viewpoint 단위) ---
def get_scene_statistics(scene_idx, valid_data):
    scene_anno_means = [] 
    scene_anno_aps = []
    scene_anno_aps_04 = []
    scene_anno_aps_08 = []
    
    view_dataset = SceneViewDataset(valid_data, scene_idx)
    view_loader = DataLoader(
        view_dataset, batch_size=1, shuffle=False, num_workers=10, 
        pin_memory=True, collate_fn=lambda x: x[0]
    )

    for data in tqdm(view_loader, desc=f"Sc {scene_idx:03d}", leave=False):
        if data[0] is None: continue
        samples, gt_dict = data
        
        chunk_size = 30 
        anno_epistemic_pts = [] 

        pred_score_list = []
        epi_list = []
        coll_prob_list = []

        for chunk in chunk_list(samples, chunk_size):
            batch_data = unified_collate_fn(chunk)
            batch = to_device(batch_data, device)
            label = batch.pop("label")
            
            pick_feat = torch.cat([label['coord'], label['normal']], dim=-1)
            with torch.no_grad():
                pred_logit, collision_logit = net(batch, pick_feat)
            
            units = pred_logit.shape[-1] // 4
            mu, v, alpha, beta = torch.split(pred_logit, units, dim=-1)
            pred_score = mu.detach().cpu().numpy()
            eps = 1e-6
            epi_raw = (beta / (v * (alpha - 1 + eps) + eps)).detach().cpu().numpy()
            coll_prob = torch.sigmoid(collision_logit).detach().cpu().numpy()
            
            # --- 💡 1차원(1D)으로 쫙 펴서 리스트에 추가 (기존 all_preds for문 삭제됨!) ---
            pred_score_list.append(pred_score.flatten())
            epi_list.append(epi_raw.flatten())
            coll_prob_list.append(coll_prob.flatten())

            epi_flat = epi_raw.flatten()
            coll_flat = coll_prob.flatten()
            
            safe_epi = epi_flat[coll_flat <= 0.5]
            if len(safe_epi) > 0:
                anno_epistemic_pts.extend(safe_epi.tolist())
        
        # 💡 [핵심] 모인 1차원 배열들을 하나의 데이터프레임으로 생성
        if pred_score_list:
            df_view = pd.DataFrame({
                'pred_score': np.concatenate(pred_score_list),
                'epi': np.concatenate(epi_list),
                'coll_prob': np.concatenate(coll_prob_list)
            })
            
            # --- 💡 GT 데이터도 반드시 .flatten()으로 1차원으로 펴서 넣기 ---
            df_view['gt_seal'] = gt_dict['seal'].numpy().flatten()
            df_view['gt_wrench'] = gt_dict['wrench'].numpy().flatten()
            df_view['gt_collision'] = gt_dict['collision'].numpy().flatten()
            
            view_ap, ap_list = calculate_overall_ap(
                df_view, 'pred_score', 'gt_seal', 'gt_wrench', 'gt_collision'
            )
            scene_anno_aps.append(view_ap)
            
            if len(ap_list) == 10:
                scene_anno_aps_04.append(ap_list[3]) # threshold 0.4
                scene_anno_aps_08.append(ap_list[7]) # threshold 0.8
            else:
                scene_anno_aps_04.append(0.0)
                scene_anno_aps_08.append(0.0)

        # Epistemic 통계
        if anno_epistemic_pts:
            anno_mean = np.mean(anno_epistemic_pts)
            scene_anno_means.append(anno_mean)

    if not scene_anno_means:
        return None
    
    return {
        'mean': np.mean(scene_anno_means),
        'std': np.std(scene_anno_means),
        'min': np.min(scene_anno_means),
        'max': np.max(scene_anno_means),
        'calc_ap': np.mean(scene_anno_aps) if scene_anno_aps else 0.0,
        'ap_04': np.mean(scene_anno_aps_04) if scene_anno_aps_04 else 0.0,
        'ap_08': np.mean(scene_anno_aps_08) if scene_anno_aps_08 else 0.0,
        'predefined_ap': scene_ap_dict.get(scene_idx, 0.0)
    }
# --- 시각화 함수 ---
def plot_scene_trend(results_df, save_path):
    fig, ax1 = plt.subplots(figsize=(15, 8))
    
    scenes = results_df['Scene'].values
    means = results_df['Mean'].values
    stds = results_df['Std'].values  # 💡 추가됨
    mins = results_df['Min'].values
    maxs = results_df['Max'].values
    
        # 💡 AP 데이터가 DataFrame에 있다고 가정
    has_ap = 'AP' in results_df.columns
    if has_ap:
        aps = results_df['AP'].values

    calc_aps = results_df['Calc_AP'].values
    aps_04 = results_df['AP_04'].values
    aps_08 = results_df['AP_08'].values

    # 배경 구역 칠하기 (도메인 분리) - ax1 기준
    ax1.axvspan(99.5, 129.5, color='royalblue', alpha=0.1, label='Seen Objects')
    ax1.axvspan(129.5, 159.5, color='orange', alpha=0.1, label='Similar Objects')
    ax1.axvspan(159.5, 189.5, color='crimson', alpha=0.1, label='Novel Objects')
    
    # [왼쪽 Y축] Epistemic Uncertainty
    line1 = ax1.plot(scenes, means, color='black', linewidth=2.5, marker='o', markersize=4, label='Epistemic Mean')
    
    # 💡 1. Min-Max 범위 (가장 넓고 연하게, alpha=0.2)
    ax1.fill_between(scenes, mins, maxs, color='lightgray', alpha=0.3, label='Viewpoint Variation (Min-Max)')
    
    # 💡 2. 평균 ± 1표준편차 범위 (Min-Max보다 좁고 약간 더 진하게, alpha=0.45)
    lower_std = np.maximum(means - stds, 0) # 불확실성은 0보다 작아질 수 없으므로 방어 코드 추가
    upper_std = means + stds
    ax1.fill_between(scenes, lower_std, upper_std, color='gray', alpha=0.45, edgecolor='none', label='±1 Std Deviation')
    
    ax1.set_xlabel('Scene Index (Increasing Domain Gap →)', fontsize=13)
    ax1.set_ylabel('Epistemic Uncertainty', fontsize=13, color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.set_xlim(99, 190)
    ax1.set_ylim(bottom=0)
    
    # 범례용 객체 추가
    lines_for_legend = line1 + [
        plt.Rectangle((0,0),1,1, color='lightgray', alpha=0.3),
        plt.Rectangle((0,0),1,1, color='gray', alpha=0.45)
    ]
    labels_for_legend = ['Epistemic Mean', 'Min-Max Range', '±1 Std Deviation']

    # 🌟 [오른쪽 Y축] 직접 계산한 3가지 AP 선 그래프 🌟
    ax2 = ax1.twinx()
    
    line2 = ax2.plot(scenes, aps, color='red', linewidth=2.5, linestyle='-', marker='^', markersize=6, label='Mean AP (Overall)')
    #line3 = ax2.plot(scenes, aps_04, color='darkorange', linewidth=2.0, linestyle='--', marker='s', markersize=5, label='AP @ 0.4 (Relaxed)')
    #line4 = ax2.plot(scenes, aps_08, color='purple', linewidth=2.0, linestyle=':', marker='d', markersize=5, label='AP @ 0.8 (Strict)')
    
    ax2.set_ylabel('Average Precision (AP)', fontsize=13, color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_ylim(1.05, 0)
    
    # 범례 합치기
    lines_for_legend += line2 #+ line3 + line4
    #labels_for_legend.extend(['Mean AP (Overall)', 'AP @ 0.4', 'AP @ 0.8'])
    labels_for_legend.append('Mean AP')

    plt.title('Epistemic Uncertainty vs Performance (AP Metrics) across Domains', fontsize=16, fontweight='bold', pad=15)
    
    # 통합 범례 표시
    ax1.legend(lines_for_legend, labels_for_legend, loc='upper left', fontsize=11, framealpha=0.9, ncol=2)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# --- 실행부 ---
if __name__ == "__main__":
    print("⏳ 데이터 로더를 준비 중입니다. (메모리에 캐싱)...")
    loaders = {
        'seen': PT_dataset(cfgs.dataset_root, split='test_seen', camera='realsense', use_color=False),
        'similar': PT_dataset(cfgs.dataset_root, split='test_similar', camera='realsense', use_color=False),
        'novel': PT_dataset(cfgs.dataset_root, split='test_novel', camera='realsense', use_color=False)
    }
    
    scene_stats = []
    
    print("\n🚀 전체 Scene(100~189)에 대한 Viewpoint Epistemic & AP 직접 계산 분석을 시작합니다!")
    
    for s_idx in range(100, 190):
        if 100 <= s_idx <= 129: active_loader = loaders['seen']
        elif 130 <= s_idx <= 159: active_loader = loaders['similar']
        elif 160 <= s_idx <= 189: active_loader = loaders['novel']
        else: continue
        
        stats = get_scene_statistics(s_idx, active_loader)
        
        if stats:
            scene_stats.append({
                'Scene': s_idx,
                'Mean': stats['mean'],
                'Std': stats['std'],     # 💡 추가됨!
                'Min': stats['min'],
                'Max': stats['max'],
                'Calc_AP': stats['calc_ap'],
                'AP_04': stats['ap_04'],
                'AP_08': stats['ap_08']
            })
            print(f"Scene {s_idx:03d} | Epi Mean: {stats['mean']:.4f} | Epi Std: {stats['std']:.4f} | Overall AP: {stats['calc_ap']:.4f} | AP@0.4: {stats['ap_04']:.4f} | AP@0.8: {stats['ap_08']:.4f}")       
        else:
            print(f"Scene {s_idx:03d} | 유효한 데이터가 없어 건너뜁니다.")

    # 결과 취합 및 시각화
    if scene_stats:
        df_results = pd.DataFrame(scene_stats)
        
        # 💡 [추가] 사전 정의된 scene_ap_dict 값을 'AP' 컬럼으로 추가
        # Scene 번호를 key로 하여 딕셔너리에서 값을 가져옵니다.
        df_results['AP'] = df_results['Scene'].map(scene_ap_dict)
        
        csv_path = os.path.join(dump_dir, 'viewpoint_trend_results_with_AP.csv')
        df_results.to_csv(csv_path, index=False)
        
        plot_path = os.path.join(dump_dir, 'epistemic_viewpoint_trend_with_multitau_AP.png')
        plot_scene_trend(df_results, plot_path)
    else:
        print("\n⚠️ 저장할 유효한 통계 데이터가 없습니다.")