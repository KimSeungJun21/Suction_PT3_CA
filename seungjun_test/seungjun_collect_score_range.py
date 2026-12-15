"""
inference 결과(score = gamma / 10)를 씬 단위로 모아서 저장하는 스크립트.
- 모델/데이터 로딩, 추론 과정은 inference_mpt.py / inference_mpt_noncol.py 와 동일
- 기본은 물체의 "모든" pick point 를 평가 (--num_pt 0). 물체 포인트를 query_size 개씩 나눠서 모델에 넣음
  (score head = kNN local, collision head = query->scene cross attention 이라 query 끼리 독립 -> 나눠 넣어도 결과 동일)
  --num_pt 1024 로 주면 기존 inference_mpt.py 와 같은 1024개 랜덤 샘플링
- 저장된 결과는 seungjun_analyze_score_range.py 로 분석 (0~1 범위 안/밖 비율, 히스토그램 등)

저장 위치: experiment/seungjun_test/score_range/<split>_<camera>[_numptXXXX]/scene_XXXX.npz
  (M = 씬 안 모든 annotation / 물체의 pick point 총 개수, 물체마다 포인트 수가 달라서 1차원으로 저장)
  score      : (M,)     float32  예측 점수 gamma/10  (클램프 하지 않은 원본 값)
  coll_logit : (M,)     float16  collision head 출력 (logit)
  gt_coll    : (M,)     uint8    GT collision (label['collision'], 없으면 전부 0)
  aleatoric  : (M,)     float16  beta / (alpha - 1)
  epistemic  : (M,)     float16  beta / (v * (alpha - 1))
  gt_seal    : (M,)     float16  GT seal score   (suction/*.npz 의 seal_score, 픽셀 단위)
  gt_wrench  : (M,)     float16  GT wrench score (학습과 동일하게 batch_get_wrench_score 로 계산)
                                 -> GT score = gt_seal * gt_wrench  (학습 target / 10 과 같은 스케일)
                                 pick point 가 GT 상 배경(seg=0)이면 NaN
  coord      : (M, 3)   float32  pick point 좌표 (카메라 좌표계, inference_mpt.py 가 저장하는 점과 같음) -> NMS 용
  normal     : (M, 3)   float16  pick point normal
  obj_id     : (M,)     int32    각 점이 속한 object 번호 (0 ~ N_obj-1)
  anno_idx   : (N_obj,) int16    각 object 가 속한 annotation 번호
  obj_npts   : (N_obj,) int32    각 object 의 pick point 개수

사용 예:
  python experiment/seungjun_test/seungjun_collect_score_range.py --split test_seen                   # 모든 포인트, 씬당 32장 (기본)
  python experiment/seungjun_test/seungjun_collect_score_range.py --split test_seen --num_pt 1024      # inference_mpt.py 와 같은 샘플링
  python experiment/seungjun_test/seungjun_collect_score_range.py --split test --scenes 100 130 160    # 일부 씬만
"""
import os
import sys
import argparse
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SEUNGJUN_TEST_DIR.parents[1]          # MPT_0402_2head_DWAloss
sys.path.insert(0, str(PROJECT_DIR))

os.environ.pop("BOOST_ROOT", None)

# Pointcept 라이브러리 경로 설정
pointcept_path = os.environ.get('POINTCEPT_PATH', None)
if pointcept_path is None:
    for cand in ["/home/kimseungjun/task/PointTransformer/Pointcept",
                 "/home/seungjun/My_ws/task/PointTransformer/Pointcept"]:
        if os.path.exists(cand):
            pointcept_path = cand
            break
if pointcept_path is not None and os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
    print(f"Pointcept path: {pointcept_path}")
else:
    print("Warning: Pointcept path not found. Please set POINTCEPT_PATH environment variable")

import cv2
import scipy.io as scio
from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn, batch_get_wrench_score, transform_point_cloud
from model_utils.loader_utils import CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask

import random
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(0)

SPLIT_SCENES = {
    'test': range(100, 190),
    'test_seen': range(100, 130),
    'test_similar': range(130, 160),
    'test_novel': range(160, 190),
}

parser = argparse.ArgumentParser()
parser.add_argument('--split', default='test_similar', choices=list(SPLIT_SCENES.keys()))
parser.add_argument('--camera', default='realsense', help='camera to use [realsense/kinect]')
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default=str('/home/seungjun/My_ws/task/PointTransformer/MPT_0402_2head_DWAloss/runs_PT_original/latest_model.pth'))
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet')
parser.add_argument('--out_dir', default=str(SEUNGJUN_TEST_DIR / 'score_range'))
parser.add_argument('--scenes', type=int, nargs='*', default=None, help='특정 씬만 (기본: split 전체)')
parser.add_argument('--anno_stride', type=int, default=8,
                    help='annotation 간격 (1=256장 전부, 8=32장). 모든 포인트 모드는 장당 ~20만 점, ~4.5초 -> 1 이면 split 당 ~10시간')
parser.add_argument('--num_workers', type=int, default=10)
parser.add_argument('--chunk_size', type=int, default=15, help='한 번에 모델에 넣는 query 묶음 수 (batch)')
parser.add_argument('--num_pt', type=int, default=0, help='0 = 물체의 모든 포인트 평가, N = N개 랜덤 샘플링 (inference_mpt.py 는 1024)')
parser.add_argument('--query_size', type=int, default=1024, help='모든 포인트 모드에서 한 query 묶음의 포인트 수')
parser.add_argument('--overwrite', action='store_true', help='이미 저장된 씬도 다시 추론')
cfgs = parser.parse_args()
print(cfgs)

device = torch.device("cuda:{}".format(cfgs.gpu_id) if torch.cuda.is_available() else "cpu")
torch.cuda.set_device(device)

print(f"Loading model from {cfgs.checkpoint_path}")
net = PTCrossATT(hidden_dim=512, nhead=4)
net.to(device)
if not os.path.exists(cfgs.checkpoint_path):
    raise FileNotFoundError(f"Checkpoint not found: {cfgs.checkpoint_path}")
checkpoint = torch.load(cfgs.checkpoint_path, map_location=device, weights_only=False)
if 'model_state_dict' in checkpoint:
    net.load_state_dict(checkpoint['model_state_dict'])
elif 'state_dict' in checkpoint:
    net.load_state_dict(checkpoint['state_dict'])
else:
    net.load_state_dict(checkpoint)
print("Model loaded successfully")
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


def compute_gt_scores(ds, scene_idx, anno_idx, pick_points, pick_normals):
    """
    test_inference 가 돌려준 pick point (카메라 좌표) 를 픽셀로 역투영해서 같은 점의 GT 를 구한다.
      seal   : suction/*.npz 의 seal_score (mask 된 픽셀 순서로 저장되어 있음)
      wrench : 해당 픽셀의 GT 물체 pose 로 학습(_get_item)과 동일하게 계산
    pick_points, pick_normals : (M, 3)  ->  return gt_seal, gt_wrench : (M,)
    """
    index = ds.sceneIds.index(f'scene_{int(scene_idx):04d}') * 256 + anno_idx
    depth = cv2.imread(ds.depthpath[index], cv2.IMREAD_UNCHANGED).astype(np.float32)
    seg = cv2.imread(ds.labelpath[index], cv2.IMREAD_UNCHANGED).astype(np.float32)
    meta = scio.loadmat(ds.metapath[index])
    obj_idxs = meta['cls_indexes'].flatten().astype(np.int32)
    poses = meta['poses']
    intrinsic = meta['intrinsic_matrix']
    camera = CameraInfo(1280.0, 720.0, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2],
                        meta['factor_depth'])
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
    H, W = depth.shape

    scene = ds.scenename[index]
    camera_poses = np.load(os.path.join(ds.root, 'scenes', scene, ds.camera, 'camera_poses.npy'))
    align_mat = np.load(os.path.join(ds.root, 'scenes', scene, ds.camera, 'cam0_wrt_table.npy'))
    camera_pose = np.dot(align_mat, camera_poses[ds.frameid[index]])
    mask = (depth > 0) & get_workspace_mask(cloud, seg, trans=camera_pose, outlier=ds.outlier)

    seal_all = np.load(ds.suctionnesspath[index])['seal_score'][:, 0]
    if len(seal_all) != mask.sum():
        raise RuntimeError(f"seal_score length {len(seal_all)} != mask size {mask.sum()} (scene {scene_idx}, anno {anno_idx})")
    pix2idx = np.full(H * W, -1, dtype=np.int64)
    pix2idx[np.flatnonzero(mask)] = np.arange(mask.sum())

    pts = pick_points.reshape(-1, 3).astype(np.float64)
    nrm = pick_normals.reshape(-1, 3).astype(np.float64)
    z = pts[:, 2]
    u = np.rint(pts[:, 0] * camera.fx / z + camera.cx).astype(np.int64)
    v = np.rint(pts[:, 1] * camera.fy / z + camera.cy).astype(np.int64)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
    # 역투영이 맞는지 depth 로 확인 (1mm 이내)
    factor_depth = float(np.asarray(meta['factor_depth']).ravel()[0])   # loadmat 결과는 (1,1) 배열
    ok = inside & (np.abs(depth[v, u] / factor_depth - z) < 1e-3)
    idx = np.where(ok, pix2idx[v * W + u], -1)

    gt_seal = np.full(len(pts), np.nan, dtype=np.float32)
    gt_seal[idx >= 0] = seal_all[idx[idx >= 0]]

    g_direction = np.array([[0, 0, -1]], dtype=np.float32)
    g_direction = transform_point_cloud(g_direction, np.linalg.inv(camera_pose), '4x4')
    g_direction = g_direction / np.linalg.norm(g_direction)
    gt_obj = np.where(ok, seg[v, u], 0).astype(np.int32)
    gt_wrench = np.full(len(pts), np.nan, dtype=np.float32)
    for obj in np.unique(gt_obj):
        pose_idx = np.flatnonzero(obj_idxs == obj)
        if obj == 0 or len(pose_idx) == 0:
            continue
        m = gt_obj == obj
        center = np.transpose(poses, (2, 0, 1))[pose_idx[0]][:3, 3]
        gt_wrench[m] = batch_get_wrench_score(pts[m], nrm[m], center, g_direction)

    return gt_seal, gt_wrench


class SceneInferenceDataset(torch.utils.data.Dataset):
    def __init__(self, pt_dataset, scene_idx, anno_list):
        self.pt_dataset = pt_dataset
        self.scene_idx = scene_idx
        self.anno_list = anno_list

    def __len__(self):
        return len(self.anno_list)

    def __getitem__(self, i):
        anno_idx = self.anno_list[i]
        num_pt = cfgs.num_pt if cfgs.num_pt > 0 else None
        samples, pick_points, pick_normals = self.pt_dataset.test_inference(self.scene_idx, anno_idx, num_pt=num_pt)
        pick_points = [np.asarray(p) for p in pick_points]        # list of (N_i, 3)
        pick_normals = [np.asarray(n) for n in pick_normals]
        obj_npts = np.array([len(p) for p in pick_points], dtype=np.int32)
        if len(samples) == 0:
            return [], [], obj_npts, anno_idx, np.zeros(0, np.float32), np.zeros(0, np.float32), None, None
        coord = np.concatenate(pick_points).astype(np.float32)
        normal = np.concatenate(pick_normals).astype(np.float32)
        gt_seal, gt_wrench = compute_gt_scores(self.pt_dataset, self.scene_idx, anno_idx, coord, normal)

        # 물체별 pick point 를 query_size 개씩 나눈 query 묶음으로 펼침 (마지막 묶음은 반복으로 채우고 valid 개수 기록)
        Q = cfgs.query_size if num_pt is None else num_pt
        expanded, valid = [], []
        for (inputs, query) in samples:
            n = len(query['coord'])
            for st in range(0, n, Q):
                nv = min(Q, n - st)
                sel = np.arange(st, st + nv)
                if nv < Q:
                    sel = np.concatenate([sel, np.resize(sel, Q - nv)])
                expanded.append((inputs, {k: v[sel] for k, v in query.items()}))
                valid.append(nv)
        return expanded, valid, obj_npts, anno_idx, gt_seal, gt_wrench, coord, normal


def collect_scene(scene_idx, valid_data):
    anno_list = list(range(0, 256, cfgs.anno_stride))
    infer_loader = torch.utils.data.DataLoader(
        SceneInferenceDataset(valid_data, scene_idx, anno_list),
        batch_size=1, shuffle=False, num_workers=cfgs.num_workers,
        pin_memory=False, collate_fn=lambda x: x[0])

    buf = {k: [] for k in ['score', 'coll_logit', 'gt_coll', 'aleatoric', 'epistemic', 'gt_seal', 'gt_wrench',
                           'coord', 'normal', 'obj_id', 'anno_idx', 'obj_npts']}
    n_obj_total = 0
    for samples, valid, obj_npts, anno_idx, gt_seal, gt_wrench, coord, normal in tqdm(infer_loader, desc=f"Scene {scene_idx:04d}", leave=False):
        if len(samples) == 0:
            continue
        n_before = sum(len(x) for x in buf['score'])
        for ci, chunk in enumerate(chunk_list(samples, cfgs.chunk_size)):
            chunk_valid = valid[ci * cfgs.chunk_size: ci * cfgs.chunk_size + len(chunk)]
            batch = to_device(unified_collate_fn(chunk), device)
            label = batch.pop("label")
            pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
            with torch.no_grad():
                pred_score_logit, collision_score = net(batch, pick_feature)

            pred_score_logit = pred_score_logit.float().cpu()
            gamma, v, alpha, beta = torch.split(pred_score_logit, 1, dim=-1)
            score = (gamma[..., 0] / 10.0).numpy()                  # inference_mpt.py 와 동일한 score
            coll = collision_score.float().cpu()[..., 0].numpy()
            ale = (beta / (alpha - 1))[..., 0].numpy()
            epi = (beta / (v * (alpha - 1)))[..., 0].numpy()
            gtc = (label['collision'].cpu().numpy() > 0.5) if 'collision' in label else np.zeros(score.shape, bool)
            for b, nv in enumerate(chunk_valid):                    # 채워 넣은(pad) 부분 버리기
                buf['score'].append(score[b, :nv])
                buf['coll_logit'].append(coll[b, :nv].astype(np.float16))
                buf['aleatoric'].append(ale[b, :nv].astype(np.float16))
                buf['epistemic'].append(epi[b, :nv].astype(np.float16))
                buf['gt_coll'].append(gtc[b, :nv].astype(np.uint8))
        n_new = sum(len(x) for x in buf['score']) - n_before
        assert n_new == obj_npts.sum() == len(gt_seal), (n_new, obj_npts.sum(), len(gt_seal))
        buf['gt_seal'].append(gt_seal.astype(np.float16))
        buf['gt_wrench'].append(gt_wrench.astype(np.float16))
        buf['coord'].append(coord)
        buf['normal'].append(normal.astype(np.float16))
        buf['obj_id'].append(np.repeat(np.arange(n_obj_total, n_obj_total + len(obj_npts), dtype=np.int32), obj_npts))
        buf['anno_idx'].append(np.full(len(obj_npts), anno_idx, dtype=np.int16))
        buf['obj_npts'].append(obj_npts)
        n_obj_total += len(obj_npts)
        torch.cuda.empty_cache()

    if len(buf['score']) == 0:
        return None
    return {k: np.concatenate(v, axis=0) for k, v in buf.items()}


if __name__ == "__main__":
    save_dir = os.path.join(cfgs.out_dir, f"{cfgs.split}_{cfgs.camera}" + (f"_numpt{cfgs.num_pt}" if cfgs.num_pt > 0 else ""))
    os.makedirs(save_dir, exist_ok=True)
    valid_data = PT_dataset(cfgs.dataset_root, split=cfgs.split, camera=cfgs.camera, use_color=False)

    scene_list = cfgs.scenes if cfgs.scenes else list(SPLIT_SCENES[cfgs.split])
    for scene_idx in scene_list:
        save_path = os.path.join(save_dir, 'scene_%04d.npz' % scene_idx)
        if os.path.exists(save_path) and not cfgs.overwrite:
            if {'gt_seal', 'obj_id', 'coord'} <= set(np.load(save_path).files):
                print(f"skip scene {scene_idx} (already saved: {save_path})")
                continue
            print(f"scene {scene_idx}: saved file is old format (no GT / coord) -> recompute")
        out = collect_scene(scene_idx, valid_data)
        if out is None:
            print(f"⚠️ No objects for scene {scene_idx}")
            continue
        np.savez_compressed(save_path, **out, anno_stride=cfgs.anno_stride, num_pt=cfgs.num_pt,
                            checkpoint=str(cfgs.checkpoint_path))
        s = out['score']
        gt = out['gt_seal'].astype(np.float32) * out['gt_wrench'].astype(np.float32)
        tqdm.write(f"  GT valid: {np.isfinite(gt).mean() * 100:.2f}% | GT==0: {(gt[np.isfinite(gt)] == 0).mean() * 100:.2f}%")
        print(f"scene {scene_idx:04d}: {len(out['obj_npts'])} objs, {s.size:,} pts | <0: {(s < 0).mean() * 100:.2f}% | "
              f"[0,1]: {((s >= 0) & (s <= 1)).mean() * 100:.2f}% | >1: {(s > 1).mean() * 100:.2f}% -> {save_path}")
