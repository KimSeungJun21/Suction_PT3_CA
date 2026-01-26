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
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'MPT_cross_attention'))
os.environ.pop("BOOST_ROOT", None)

# Pointcept 라이브러리 경로 설정
pointcept_path = os.environ.get('POINTCEPT_PATH', None)
if pointcept_path is None:
    # 프로젝트 내 Pointcept-main 디렉토리 찾기
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pointcept_path = os.path.join(base_dir, 'MPT_cross_attention_0119', 'Pointcept-main')
    
    # Pointcept-main이 없으면 기본 경로 시도
    if not os.path.exists(pointcept_path):
        pointcept_path = "/home/kimseungjun/task/PointTransformer/Pointcept"

if os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
    print(f"Pointcept path: {pointcept_path}")
else:
    print(f"Warning: Pointcept path not found: {pointcept_path}")
    print("Please set POINTCEPT_PATH environment variable or ensure Pointcept-main is in MPT_cross_attention/")
sys.path.insert(0, "/home/kimseungjun/task/PointTransformer/MPT_cross_attention")
#from utils.data_utils import CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask
from MPT_cross_attention_0119.models.My_model import PTCrossATT
from MPT_cross_attention_0119.model_utils.data_loader_suctionnet import (
    CenterShift, NormalizeColor, ToTensor, Collect, GridSample, SphereCrop
)
from MPT_cross_attention_0119.model_utils.loader_utils import (CenterShift,NormalizeColor,ToTensor,Collect,GridSample,SphereCrop,
                                        CameraInfo, create_point_cloud_from_depth_image,get_workspace_mask)

from MPT_cross_attention_0119.model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn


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
parser.add_argument('--split', default='test_novel', help='dataset split [default: test_seen]')
parser.add_argument('--camera', default='realsense', help='camera to use [default: realsense]')
parser.add_argument('--dump_dir', default='mpt_cross_attention_0119', help='where to save')
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default='MPT_cross_attention_0119/runs_PT/best_model_loss.pth', help='path to checkpoint')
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

# Setup transforms (similar to data loader)
# Note: mode='train'을 사용 (test mode는 list를 반환하므로 부적합)
# GridSample의 keys에 모든 필드를 포함하여 동일한 크기로 유지
# IMPORTANT: Train 코드(trainer_bce_noevi.py)는 grid_size=0.05를 사용하므로, 일관성을 위해 0.05로 고정
# voxel_size는 다른 용도(get_visible_pcd 등)로 사용되지만, GridSample에는 사용하지 않음
CenterShift1 = CenterShift(apply_z=True)
# Train과 일관성을 위해 grid_size=0.05로 하드코딩 (trainer_bce_noevi.py의 PT_data_loader와 동일)
grid_size = 0.05  # Train 코드와 일치하도록 고정
gridsample = GridSample(
    grid_size=grid_size, 
    mode='train', 
    return_grid_coord=True, 
    hash_type="fnv",
    keys=("coord", "normal", "color", "segment")  # 모든 필드를 동일하게 처리
)
spherecrop = SphereCrop(point_max=30000, mode='random')  # train과 동일하게 30000 사용
CenterShift2 = CenterShift(apply_z=False)
normalizecolors = NormalizeColor()
totensor = ToTensor()
collect = Collect(keys=["coord", "normal", "color", "segment"])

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

def _format_tensor_info(tensor, max_samples=3):
    """Format tensor information for debugging (shape + first few samples)"""
    if tensor is None or isinstance(tensor, str):
        return str(tensor)
    if isinstance(tensor, (torch.Tensor, np.ndarray)):
        shape = tensor.shape
        if len(tensor) > 0:
            samples = tensor[:max_samples] if len(tensor) > max_samples else tensor
            return f"{shape} (first {min(max_samples, len(tensor))}: {samples.tolist() if len(samples) <= max_samples else '...'})"
        else:
            return f"{shape} (empty)"
    return str(tensor)

def _get_shape(data_dict, key):
    """Helper function to get shape safely"""
    val = data_dict.get(key)
    if val is None:
        return 'N/A'
    if isinstance(val, (np.ndarray, torch.Tensor)):
        return val.shape
    return type(val).__name__

def scene_transform(input_dict, debug=False):
    """Transform scene point cloud"""
    if debug:
        print(f"  [Scene Transform] Input: coord={input_dict['coord'].shape}, normal={input_dict['normal'].shape}, color={input_dict['color'].shape}")
    
    data_dict, shift1 = CenterShift1(input_dict)
    if debug:
        print(f"  [After CenterShift1] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict = gridsample(data_dict)
    if debug:
        print(f"  [After GridSample] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict = spherecrop(data_dict)
    if debug:
        print(f"  [After SphereCrop] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict, shift2 = CenterShift2(data_dict)
    if debug:
        print(f"  [After CenterShift2] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict = normalizecolors(data_dict)
    if debug:
        print(f"  [After NormalizeColor] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict = totensor(data_dict)
    if debug:
        print(f"  [After ToTensor] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict = collect(data_dict)
    if debug:
        print(f"  [After Collect] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    return data_dict, shift1, shift2

def target_transform(input_dict, shift1, shift2, debug=False):
    """Transform target point cloud"""
    if debug:
        print(f"  [Target Transform] Input: coord={input_dict['coord'].shape}, normal={input_dict['normal'].shape}, color={input_dict['color'].shape}")
    
    input_dict["coord"] = input_dict["coord"] - shift1
    data_dict = gridsample(input_dict)
    if debug:
        print(f"  [After GridSample] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict = spherecrop(data_dict)
    if debug:
        print(f"  [After SphereCrop] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict["coord"] = data_dict["coord"] - shift2
    data_dict = normalizecolors(data_dict)
    if debug:
        print(f"  [After NormalizeColor] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict = totensor(data_dict)
    if debug:
        print(f"  [After ToTensor] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    data_dict = collect(data_dict)
    if debug:
        print(f"  [After Collect] coord={_get_shape(data_dict, 'coord')}, normal={_get_shape(data_dict, 'normal')}, color={_get_shape(data_dict, 'color')}")
    
    return data_dict



def inference(scene_idx,valid_data):
    infer_time_list = []
    for anno_idx in range(256):
        samples,pick_suction_points,pick_normal_points = valid_data.test_inference(scene_idx,anno_idx)
        
        chunk_size = 4  # or 5
        all_scores = []
        all_sigmas = []

        start = 0
        for chunk in chunk_list(samples, chunk_size):
            batch_data = unified_collate_fn(chunk)
            batch = to_device(batch_data, device)
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
            inputs = batch
            with torch.no_grad():
                pred_score_logit,pred_sigma_logit  = net(inputs,pick_feature)

            all_scores.append(pred_score_logit.detach().cpu())
            all_sigmas.append(pred_sigma_logit.detach().cpu())

            torch.cuda.empty_cache()  # optional but helpful


        pred_score_logit = torch.cat(all_scores, dim=0)   # (B_total, N, 1)
        pred_sigma_logit = torch.cat(all_sigmas, dim=0)

        val_unc_min = pred_sigma_logit.min(dim=1, keepdim=True)[0] # (8, 1, 1)
        val_unc_max = pred_sigma_logit.max(dim=1, keepdim=True)[0] # (8, 1, 1)
        # min-max normalization
        val_uncertainty_norm = (pred_sigma_logit - val_unc_min) / (val_unc_max - val_unc_min + 1e-6)

        val_uncertainty_flat  = val_uncertainty_norm.squeeze(-1)

        scores_flat = pred_score_logit.squeeze(-1)
        #scores = np_pred_score.squeeze(-1)
        topk_scores, topk_indices = torch.topk(scores_flat*(1-val_uncertainty_flat), k=200, dim=1, largest=True, sorted=True)

        scores = scores_flat.detach().cpu().numpy()
        top_suction_indices = topk_indices.detach().cpu().numpy()

        if torch.is_tensor(pick_normal_points):
            pick_normal_points = pick_normal_points.numpy()
        if torch.is_tensor(pick_suction_points):
            pick_suction_points = pick_suction_points.numpy()

        B = scores.shape[0]
        batch_idx = np.arange(B)[:, None]
        # top_scores, top_indices = torch.topk(
        #     scores, k=top_k, dim=1, largest=True, sorted=True
        # )

        suction_arr = np.concatenate([
            scores[batch_idx, top_suction_indices][..., np.newaxis],      # (B, K, 1)
            pick_normal_points[batch_idx, top_suction_indices] ,
            pick_suction_points[batch_idx, top_suction_indices],          # (B, K, 3)
        ], axis=-1)

        suction_arr = suction_arr.reshape(-1, 7)

        if len(suction_arr)>0:
            suction_dir = os.path.join(dump_dir, split, 'scene_%04d'%scene_idx, camera, 'suction')
            os.makedirs(suction_dir, exist_ok=True)
            print('Saving:', suction_dir+'/%04d.npz'%anno_idx)
            np.savez(suction_dir+'/%04d.npz'%anno_idx, suction_arr)
        else:
            print(f"No suctions generated for scene {scene_idx}, annotation {anno_idx}")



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
        inference(scene_idx,valid_data)

