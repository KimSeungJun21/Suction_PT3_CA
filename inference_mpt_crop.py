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

# Add paths for MPT model
os.environ.pop("BOOST_ROOT", None)

# 현재 파일의 디렉토리 (MPT_cross_attention)
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# Pointcept 라이브러리 경로 설정
pointcept_path = os.environ.get('POINTCEPT_PATH', None)
if pointcept_path is None:
    # 프로젝트 루트 디렉토리 찾기
    base_dir = os.path.dirname(current_dir)  # UISN-master
    pointcept_path = os.path.join(base_dir, 'Pointcept-main')
    
    # Pointcept-main이 없으면 기본 경로 시도
    if not os.path.exists(pointcept_path):
        pointcept_path = "/home/robot/Downloads/UISN-master/Pointcept-main"

if os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
    print(f"Pointcept path: {pointcept_path}")
else:
    print(f"Warning: Pointcept path not found: {pointcept_path}")
    print("Please set POINTCEPT_PATH environment variable or ensure Pointcept-main is in MPT_cross_attention/")

# ✅ Crop 버전으로 변경
from models.My_model import PTCrossATT
# ⚠️ 참고: transform 클래스들은 test_inference() 내부에서 사용되므로 여기서는 import 불필요
# from model_utils.data_loader_suctionnet_crop import (
#     CenterShift, NormalizeColor, ToTensor, Collect, GridSample, SphereCrop
# )

# ✅ Crop 버전으로 변경
from model_utils.data_loader_suctionnet_crop import PT_dataset, unified_collate_fn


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

parser = argparse.ArgumentParser()
parser.add_argument('--split', default='test_seen', help='dataset split [default: test_seen]')
parser.add_argument('--camera', default='realsense', help='camera to use [default: realsense]')
parser.add_argument('--dump_dir', default='mpt_cross_attention_0119', help='where to save')
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default='trainer/runs_PT/best_model_loss.pth', help='path to checkpoint (trainer_bce_noevi_crop.py로 학습된 모델)')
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

# ⚠️ 주의: 아래 transform 함수들은 실제로 사용되지 않습니다.
# test_inference() 메서드가 이미 모든 변환을 수행하므로 불필요합니다.
# 참고용으로만 남겨두었으며, 실제 데이터 변환은 data_loader_suctionnet_crop.py에서 수행됩니다.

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

# ⚠️ 참고: test_inference() 메서드가 이미 모든 데이터 변환을 수행하므로
# 별도의 transform 함수는 필요하지 않습니다.



def inference(scene_idx, valid_data):
    infer_time_list = []
    for anno_idx in range(256):
        # 1. 데이터 로드 및 추론
        batch_data, pick_suction_points, pick_normal_points = valid_data.test_inference(scene_idx, anno_idx)
        
        batch = to_device(batch_data, device)
        label = batch.pop("label")
        pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
        
        with torch.no_grad():
            # ✅ 모델이 score와 collision_logit을 반환하므로 수정
            pred_score, pred_collision_logit = net(batch, pick_feature)  # (B, N_picks, 1), (B, N_picks, 1)
            # Score만 사용 (Collision 정보는 필요시 사용 가능)
        
        # 2. 확률값 변환 및 Numpy화 (중요!)
        # 모델에서 이미 sigmoid가 적용되어 있으므로 추가 sigmoid 불필요
        prob_scores = pred_score.squeeze(-1).detach().cpu().numpy() # (B, 1024)
        # print(f"prob_scores shape: {prob_scores.shape}, sample values: {prob_scores[0, :5]}")
        
        
        # 3. Top-K 인덱스 추출
        top_k = min(200, prob_scores.shape[1])
        top_indices = np.argsort(-prob_scores, axis=1)[:, :top_k]
        
        B = prob_scores.shape[0]
        batch_idx = np.arange(B)[:, None]

        # Tensor인 경우 Numpy로 변환 (안전장치)
        if torch.is_tensor(pick_normal_points):
            pick_normal_points = pick_normal_points.numpy()
        if torch.is_tensor(pick_suction_points):
            pick_suction_points = pick_suction_points.numpy()

        # 4. 순서 교정 및 2D 평탄화 (Score, Normal, Point)
        suction_arr = np.concatenate([
            prob_scores[batch_idx, top_indices][..., np.newaxis], # Col 0: Score
            pick_normal_points[batch_idx, top_indices],           # Col 1-3: Direction (Normal)
            pick_suction_points[batch_idx, top_indices],          # Col 4-6: Translation (Point)
        ], axis=-1)
        
        # (B, K, 7) -> (B*K, 7)로 변환하여 평가 엔진 호환성 확보
        suction_arr = suction_arr.reshape(-1, 7)
        
        # 5. 저장
        if len(suction_arr) > 0:
            suction_dir = os.path.join(dump_dir, split, 'scene_%04d'%scene_idx, camera, 'suction')
            os.makedirs(suction_dir, exist_ok=True)
            # npz 내부에 저장될 때의 키 값 문제를 피하기 위해 .npy 저장을 권장하거나 키를 명시하세요.
            save_path = os.path.join(suction_dir, f'{anno_idx:04d}.npz')
            np.savez(save_path, suction_arr)  # 키 이름 없이 저장하면 자동으로 'arr_0'로 저장됨
            print(f'Saving: {save_path}')



if __name__ == "__main__":
    scene_list = []
    # ✅ Crop 버전으로 변경
    valid_data = PT_dataset(dataset_root, split=split, camera='realsense', use_color=True)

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
        inference(scene_idx,valid_data)

