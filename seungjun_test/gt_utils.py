"""
pick point 의 GT (seal / wrench / collision) 계산 — seungjun_collect_score_range.py 의 compute_gt_scores 와 같은 방식
  pick point(카메라 좌표)를 픽셀로 역투영 → suction label (seal_score, collision), GT 물체 pose 로 wrench 계산
  ※ workspace mask 는 현재 data loader 의 test_inference 와 같은 outlier=0.02 (label 이 이 mask 기준으로 저장됨)
"""
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # MPT_0402_2head_DWAloss


def compute_gt(ds, scene_idx, anno_idx, pick_points, pick_normals):
    """return gt_seal, gt_wrench (float32, 배경/역투영 실패는 NaN), gt_coll (uint8, 실패는 0)"""
    import cv2
    import scipy.io as scio
    from model_utils.data_loader_suctionnet import batch_get_wrench_score, transform_point_cloud
    from model_utils.loader_utils import CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask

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
    mask = (depth > 0) & get_workspace_mask(cloud, seg, trans=camera_pose, outlier=0.02)

    label = np.load(ds.suctionnesspath[index])
    seal_all = label['seal_score'][:, 0]
    coll_all = label['collision'].reshape(-1) if 'collision' in label.files else np.zeros(len(seal_all), bool)
    if len(seal_all) != mask.sum() or len(coll_all) != len(seal_all):
        raise RuntimeError(f"label length {len(seal_all)}/{len(coll_all)} != mask size {mask.sum()} "
                           f"(scene {scene_idx}, anno {anno_idx})")
    pix2idx = np.full(H * W, -1, dtype=np.int64)
    pix2idx[np.flatnonzero(mask)] = np.arange(mask.sum())

    pts = pick_points.reshape(-1, 3).astype(np.float64)
    nrm = pick_normals.reshape(-1, 3).astype(np.float64)
    z = pts[:, 2]
    u = np.rint(pts[:, 0] * camera.fx / z + camera.cx).astype(np.int64)
    v = np.rint(pts[:, 1] * camera.fy / z + camera.cy).astype(np.int64)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
    factor_depth = float(np.asarray(meta['factor_depth']).ravel()[0])
    ok = inside & (np.abs(depth[v, u] / factor_depth - z) < 1e-3)   # 역투영이 맞는지 depth 로 확인 (1mm 이내)
    idx = np.where(ok, pix2idx[v * W + u], -1)
    hit = idx >= 0

    gt_seal = np.full(len(pts), np.nan, dtype=np.float32)
    gt_seal[hit] = seal_all[idx[hit]]
    gt_coll = np.zeros(len(pts), dtype=np.uint8)
    gt_coll[hit] = coll_all[idx[hit]].astype(np.uint8)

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
    return gt_seal, gt_wrench, gt_coll
