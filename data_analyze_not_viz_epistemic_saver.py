import os
import sys
import argparse
import numpy as np
import torch
import pandas as pd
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
    100: 0.328760, 101: 0.398267, 102: 0.394137, 103: 0.295181, 104: 0.488647,
    105: 0.275923, 106: 0.634149, 107: 0.330153, 108: 0.424149, 109: 0.443898,
    110: 0.328274, 111: 0.444841, 112: 0.407149, 113: 0.553947, 114: 0.348750,
    115: 0.367543, 116: 0.409228, 117: 0.245929, 118: 0.475829, 119: 0.466716,
    120: 0.391305, 121: 0.524004, 122: 0.389145, 123: 0.313190, 124: 0.352654,
    125: 0.338064, 126: 0.362096, 127: 0.152894, 128: 0.362478, 129: 0.498870,
    130: 0.298960, 131: 0.366729, 132: 0.464846, 133: 0.371680, 134: 0.451909,
    135: 0.416046, 136: 0.626527, 137: 0.438198, 138: 0.601098, 139: 0.454868,
    140: 0.412173, 141: 0.514422, 142: 0.392785, 143: 0.438069, 144: 0.437329,
    145: 0.315707, 146: 0.589611, 147: 0.261628, 148: 0.507724, 149: 0.508355,
    150: 0.260557, 151: 0.420057, 152: 0.718285, 153: 0.361874, 154: 0.587079,
    155: 0.497581, 156: 0.534977, 157: 0.251286, 158: 0.168300, 159: 0.196067,
    160: 0.046693, 161: 0.032247, 162: 0.108727, 163: 0.116175, 164: 0.166339,
    165: 0.113388, 166: 0.211549, 167: 0.077495, 168: 0.052048, 169: 0.060572,
    170: 0.070673, 171: 0.055891, 172: 0.090727, 173: 0.075498, 174: 0.062542,
    175: 0.109439, 176: 0.039661, 177: 0.102367, 178: 0.019670, 179: 0.009793,
    180: 0.023151, 181: 0.057265, 182: 0.064044, 183: 0.079328, 184: 0.087459,
    185: 0.078452, 186: 0.103184, 187: 0.024364, 188: 0.266940, 189: 0.529667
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

# (인퍼런스 함수들 get_scene_statistics 등은 파일 호출 방식에서는 생략하셔도 무방하지만, 전체 구조 유지를 위해 원본대로 두셔도 됩니다.)

# --- 시각화 함수 ---
def plot_scene_trend(results_df, save_path):
    fig, ax1 = plt.subplots(figsize=(15, 8))
    
    scenes = results_df['Scene'].values
    means = results_df['Mean'].values
    stds = results_df['Std'].values
    mins = results_df['Min'].values
    maxs = results_df['Max'].values
    
    # 여기서 사전 정의된 AP값을 사용 (아래 메인에서 'AP' 컬럼으로 매핑됨)
    aps = results_df['AP'].values

    # 배경 구역 칠하기 (도메인 분리)
    ax1.axvspan(99.5, 129.5, color='royalblue', alpha=0.1, label='Seen Objects')
    ax1.axvspan(129.5, 159.5, color='orange', alpha=0.1, label='Similar Objects')
    ax1.axvspan(159.5, 189.5, color='crimson', alpha=0.1, label='Novel Objects')
    
    # 1. Min-Max 영역 (가장 넓고 연하게)
    fill_minmax = ax1.fill_between(scenes, mins, maxs, color='lightgray', alpha=0.3, label='Viewpoint Min-Max')
    
    # 2. Std 영역 (Mean 기준 ±1 표준편차, 0 이하로 내려가지 않도록 방어)
    lower_std = np.maximum(means - stds, 0)
    upper_std = means + stds
    fill_std = ax1.fill_between(scenes, lower_std, upper_std, color='gray', alpha=0.45, edgecolor='none', label='±1 Std Deviation')
    
    # 3. 평균 선 그래프
    line1 = ax1.plot(scenes, means, color='black', linewidth=2.5, marker='o', markersize=4, label='Epistemic Mean')

    ax1.set_xlabel('Scene Index (Increasing Domain Gap →)', fontsize=13)
    ax1.set_ylabel('Epistemic Uncertainty', fontsize=13, color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.set_xlim(99, 190)
    ax1.set_ylim(bottom=0)
    
    # 범례용 객체 구성
    lines_for_legend = line1 + [
        plt.Rectangle((0,0),1,1, color='gray', alpha=0.45),
        plt.Rectangle((0,0),1,1, color='lightgray', alpha=0.3)
    ]
    labels_for_legend = ['Epistemic Mean', '±1 Std Deviation', 'Viewpoint Variation (Min-Max)']

    # 🌟 [오른쪽 Y축] 평균 AP 선 그래프 🌟
    ax2 = ax1.twinx()
    line2 = ax2.plot(scenes, aps, color='red', linewidth=2.5, linestyle='-', marker='^', markersize=6, label='Mean AP')
    
    ax2.set_ylabel('Average Precision (AP)', fontsize=13, color='red')
    ax2.tick_params(axis='y', labelcolor='red')
    ax2.set_ylim(1.05, -0.05)
    
    # ax1과 ax2 범례 합치기
    lines_for_legend += line2
    labels_for_legend.append('Mean AP')

    plt.title('Epistemic Uncertainty (with Std) vs Average Precision across Domains', fontsize=16, fontweight='bold', pad=15)
    
    ax1.legend(lines_for_legend, labels_for_legend, loc='upper left', fontsize=11, framealpha=0.9, ncol=2)
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# --- 실행부 ---
if __name__ == "__main__":
    csv_path = os.path.join('/home/seungjun/My_ws/task/PointTransformer/MPT_0402_2head_DWAloss/experiment/epistemic_domain_trend', 'viewpoint_trend_results_with_AP.csv') # 실제 저장하신 파일명에 맞게 수정하세요! (예: viewpoint_trend_results.csv)
    plot_path = os.path.join(dump_dir, 'epistemic_viewpoint_trend_with_std.png')

    if os.path.exists(csv_path):
        print(f"\n📂 이미 저장된 결과 파일을 발견했습니다! 데이터를 불러옵니다: {csv_path}")
        df_results = pd.read_csv(csv_path)
        
        # 💡 [핵심] CSV 파일의 'Scene' 컬럼을 바탕으로, 사전 정의된 딕셔너리 값 매핑
        df_results['AP'] = df_results['Scene'].map(scene_ap_dict)
        
        plot_scene_trend(df_results, plot_path)
        print(f"📈 그래프 이미지(Std 반영) 업데이트 완료: {plot_path}")

    else:
        print(f"⚠️ 저장된 CSV 파일({csv_path})을 찾을 수 없습니다. 경로와 파일명을 다시 확인해주세요.")