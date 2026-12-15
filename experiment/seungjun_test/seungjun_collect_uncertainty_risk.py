"""Collect per-candidate predictions and GT for uncertainty risk--coverage.

This collector intentionally saves raw collision logits and every sampled
candidate.  Collision thresholds and rejection policies are applied later by
``seungjun_analyze_uncertainty_risk_coverage.py`` so they do not require
another model inference run.

One invocation can collect all three official test splits.  In addition to
the raw 1024 candidates per predicted object, each scene file contains the
standard inference top-k representation ``suction_arr`` with columns
``[score, normal_x, normal_y, normal_z, point_x, point_y, point_z]``.

The local PT_dataset.test_inference implementation always samples 1024 points
per predicted object, so this script follows that exact inference path.
"""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.io as scio
import torch
from tqdm import tqdm


SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SEUNGJUN_TEST_DIR.parents[1]
sys.path.insert(0, str(PROJECT_DIR))
os.environ.pop("BOOST_ROOT", None)

pointcept_path = os.environ.get("POINTCEPT_PATH")
if pointcept_path is None:
    for candidate in (
        "/home/kimseungjun/task/PointTransformer/Pointcept",
        "/home/seungjun/My_ws/task/PointTransformer/Pointcept",
    ):
        if os.path.exists(candidate):
            pointcept_path = candidate
            break
if pointcept_path and os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
else:
    print("Warning: Pointcept path not found; set POINTCEPT_PATH if import fails")

from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import (
    PT_dataset,
    batch_get_wrench_score,
    transform_point_cloud,
    unified_collate_fn,
)
from model_utils.loader_utils import CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask


SPLIT_SCENES = {
    "test": range(100, 190),
    "test_seen": range(100, 130),
    "test_similar": range(130, 160),
    "test_novel": range(160, 190),
}
NUM_PT = 1024


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", required=True, help="새 weight/checkpoint 경로")
    parser.add_argument("--run_name", required=True, help="weight를 구분할 출력 폴더 이름")
    split_group = parser.add_mutually_exclusive_group(required=True)
    split_group.add_argument("--split", choices=list(SPLIT_SCENES), help="기존 단일 split 실행")
    split_group.add_argument(
        "--splits", nargs="+", choices=list(SPLIT_SCENES),
        help="한 번의 실행에서 여러 split을 순차 추론",
    )
    split_group.add_argument(
        "--all_splits", action="store_true",
        help="test_seen, test_similar, test_novel을 한 번에 순차 추론",
    )
    parser.add_argument("--camera", default="realsense", choices=["realsense", "kinect"])
    parser.add_argument("--gpu_id", default="0")
    parser.add_argument("--dataset_root", default="/home/seungjun/My_ws/graspnet_data/suctionnet")
    parser.add_argument("--out_root", default=str(SEUNGJUN_TEST_DIR / "risk_data"))
    parser.add_argument("--scenes", type=int, nargs="*", default=None)
    parser.add_argument("--anno_stride", type=int, default=1, help="1이면 256 view 전부")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=15)
    parser.add_argument("--top_k", type=int, default=200, help="기존 inference 형식으로 저장할 물체별 후보 수")
    parser.add_argument(
        "--inference_coll_thresh", type=float, default=0.5,
        help="suction_arr top-k 선택에만 적용되는 기존 inference collision threshold",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_device(item, device) for item in value]
    return value


def checkpoint_hash(path, block_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def saved_scene_matches(path, metadata):
    """Return True only when an existing scene is safe to reuse."""
    required = {
        "suction_arr", "suction_total_uncertainty", "suction_obj_id",
        "suction_anno_idx", "suction_candidate_idx", "suction_rank",
    }
    try:
        with np.load(path, allow_pickle=False) as saved:
            if not required.issubset(saved.files):
                return False
            return (
                int(saved["schema_version"]) >= 2
                and str(saved["checkpoint_sha256"]) == metadata["checkpoint_sha256"]
                and str(saved["split"]) == metadata["split"]
                and str(saved["camera"]) == metadata["camera"]
                and int(saved["num_pt"]) == metadata["num_pt"]
                and int(saved["top_k"]) == metadata["top_k"]
                and np.isclose(float(saved["inference_coll_thresh"]), metadata["inference_coll_thresh"])
                and int(saved["anno_stride"]) == metadata["anno_stride"]
            )
    except (OSError, ValueError, KeyError):
        return False


def compute_gt_scores(dataset, scene_idx, anno_idx, pick_points, pick_normals):
    """Project sampled points back to pixels and reproduce seal*wrench GT."""
    index = dataset.sceneIds.index(f"scene_{int(scene_idx):04d}") * 256 + int(anno_idx)
    depth = cv2.imread(dataset.depthpath[index], cv2.IMREAD_UNCHANGED).astype(np.float32)
    seg = cv2.imread(dataset.labelpath[index], cv2.IMREAD_UNCHANGED).astype(np.float32)
    meta = scio.loadmat(dataset.metapath[index])
    obj_idxs = meta["cls_indexes"].flatten().astype(np.int32)
    poses = meta["poses"]
    intrinsic = meta["intrinsic_matrix"]
    # Keep the original MATLAB array for point-cloud construction.  The local
    # loader does the same; converting it to a Python scalar slightly changes
    # a boundary coordinate in a few frames and can change workspace-mask
    # membership by one pixel.
    factor_depth_raw = meta["factor_depth"]
    factor_depth = float(np.asarray(factor_depth_raw).ravel()[0])
    camera = CameraInfo(
        1280.0,
        720.0,
        intrinsic[0][0],
        intrinsic[1][1],
        intrinsic[0][2],
        intrinsic[1][2],
        factor_depth_raw,
    )
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
    height, width = depth.shape

    scene = dataset.scenename[index]
    camera_poses = np.load(os.path.join(dataset.root, "scenes", scene, dataset.camera, "camera_poses.npy"))
    align = np.load(os.path.join(dataset.root, "scenes", scene, dataset.camera, "cam0_wrt_table.npy"))
    camera_pose = align @ camera_poses[dataset.frameid[index]]
    # The copied loader's test_inference path uses 0.02 explicitly.  Use the
    # same workspace mask here so pixel indices line up with seal_score.
    mask = (depth > 0) & get_workspace_mask(cloud, seg, trans=camera_pose, outlier=0.02)

    seal_all = np.load(dataset.suctionnesspath[index])["seal_score"][:, 0]
    if len(seal_all) != int(mask.sum()):
        raise RuntimeError(
            f"seal_score length {len(seal_all)} != workspace size {int(mask.sum())} "
            f"(scene {scene_idx}, annotation {anno_idx})"
        )
    pixel_to_score = np.full(height * width, -1, dtype=np.int64)
    pixel_to_score[np.flatnonzero(mask)] = np.arange(mask.sum())

    points = np.asarray(pick_points, dtype=np.float64).reshape(-1, 3)
    normals = np.asarray(pick_normals, dtype=np.float64).reshape(-1, 3)
    z = points[:, 2]
    u = np.rint(points[:, 0] * camera.fx / z + camera.cx).astype(np.int64)
    v = np.rint(points[:, 1] * camera.fy / z + camera.cy).astype(np.int64)
    inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u_clip = np.clip(u, 0, width - 1)
    v_clip = np.clip(v, 0, height - 1)
    matches_depth = np.abs(depth[v_clip, u_clip] / factor_depth - z) < 1e-3
    good = inside & matches_depth
    score_idx = np.where(good, pixel_to_score[v_clip * width + u_clip], -1)

    gt_seal = np.full(len(points), np.nan, dtype=np.float32)
    gt_seal[score_idx >= 0] = seal_all[score_idx[score_idx >= 0]]

    gravity = transform_point_cloud(
        np.array([[0, 0, -1]], dtype=np.float32), np.linalg.inv(camera_pose), "4x4"
    )
    gravity = gravity / np.linalg.norm(gravity)
    gt_obj = np.where(good, seg[v_clip, u_clip], 0).astype(np.int32)
    gt_wrench = np.full(len(points), np.nan, dtype=np.float32)
    pose_array = np.transpose(poses, (2, 0, 1))
    for obj in np.unique(gt_obj):
        pose_idx = np.flatnonzero(obj_idxs == obj)
        if obj == 0 or len(pose_idx) == 0:
            continue
        selected = gt_obj == obj
        center = pose_array[pose_idx[0]][:3, 3]
        gt_wrench[selected] = batch_get_wrench_score(points[selected], normals[selected], center, gravity)
    return gt_seal, gt_wrench


class SceneDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, scene_idx, annotation_ids):
        self.dataset = dataset
        self.scene_idx = scene_idx
        self.annotation_ids = annotation_ids

    def __len__(self):
        return len(self.annotation_ids)

    def __getitem__(self, index):
        anno_idx = self.annotation_ids[index]
        samples, points, normals = self.dataset.test_inference(self.scene_idx, anno_idx)
        points = np.asarray(points)
        normals = np.asarray(normals)
        if len(samples) == 0:
            return [], anno_idx, points, normals, np.zeros(0, np.float32), np.zeros(0, np.float32)
        if len(samples) != len(points) or points.shape[1] != NUM_PT:
            raise RuntimeError(
                f"test_inference shape mismatch: samples={len(samples)}, points={points.shape}; "
                f"this collector expects {NUM_PT} points/object"
            )
        gt_seal, gt_wrench = compute_gt_scores(self.dataset, self.scene_idx, anno_idx, points, normals)
        return samples, anno_idx, points, normals, gt_seal, gt_wrench


def collect_scene(scene_idx, dataset, model, device, cfg):
    annotation_ids = list(range(0, 256, cfg.anno_stride))
    loader = torch.utils.data.DataLoader(
        SceneDataset(dataset, scene_idx, annotation_ids),
        batch_size=1,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lambda batch: batch[0],
    )
    keys = (
        "score", "coll_logit", "gt_coll", "aleatoric", "epistemic",
        "gt_seal", "gt_wrench", "coord", "normal", "obj_id", "anno_idx", "obj_npts",
    )
    buffer = {key: [] for key in keys}
    next_obj_id = 0

    for samples, anno_idx, points, normals, gt_seal, gt_wrench in tqdm(
        loader, desc=f"scene_{scene_idx:04d}", leave=False
    ):
        if len(samples) == 0:
            continue
        n_objects = len(samples)
        for start in range(0, n_objects, cfg.chunk_size):
            chunk = samples[start:start + cfg.chunk_size]
            batch = to_device(unified_collate_fn(chunk), device)
            label = batch.pop("label")
            pick_feature = torch.cat([label["coord"], label["normal"]], dim=-1)
            with torch.inference_mode():
                prediction, collision = model(batch, pick_feature)
            prediction = prediction.float().cpu()
            gamma, evidence_v, alpha, beta = torch.split(prediction, 1, dim=-1)
            score = (gamma[..., 0] / 10.0).numpy()
            coll_logit = collision.float().cpu()[..., 0].numpy()
            aleatoric = (beta / (alpha - 1))[..., 0].numpy()
            epistemic = (beta / (evidence_v * (alpha - 1)))[..., 0].numpy()
            gt_collision = label.get("collision")
            if gt_collision is None:
                gt_collision = np.zeros(score.shape, dtype=np.uint8)
            else:
                gt_collision = (gt_collision.cpu().numpy() > 0.5).astype(np.uint8)
            buffer["score"].append(score.reshape(-1).astype(np.float32))
            buffer["coll_logit"].append(coll_logit.reshape(-1).astype(np.float16))
            buffer["aleatoric"].append(aleatoric.reshape(-1).astype(np.float32))
            buffer["epistemic"].append(epistemic.reshape(-1).astype(np.float32))
            buffer["gt_coll"].append(gt_collision.reshape(-1))

        expected = n_objects * NUM_PT
        if len(gt_seal) != expected:
            raise RuntimeError(f"GT length {len(gt_seal)} != {expected} at scene={scene_idx}, anno={anno_idx}")
        buffer["gt_seal"].append(np.asarray(gt_seal, dtype=np.float32))
        buffer["gt_wrench"].append(np.asarray(gt_wrench, dtype=np.float32))
        buffer["coord"].append(np.asarray(points, dtype=np.float32).reshape(-1, 3))
        buffer["normal"].append(np.asarray(normals, dtype=np.float16).reshape(-1, 3))
        buffer["obj_id"].append(np.repeat(np.arange(next_obj_id, next_obj_id + n_objects), NUM_PT).astype(np.int32))
        buffer["anno_idx"].append(np.full(n_objects, int(anno_idx), dtype=np.int16))
        buffer["obj_npts"].append(np.full(n_objects, NUM_PT, dtype=np.int32))
        next_obj_id += n_objects

    if not buffer["score"]:
        return None
    result = {key: np.concatenate(values) for key, values in buffer.items()}
    add_inference_topk(result, cfg.top_k, cfg.inference_coll_thresh)
    return result


def add_inference_topk(result, top_k, coll_thresh):
    """Add inference-compatible top-k rows and their traceability fields.

    The ranking exactly follows ``inference_mpt.py``: predicted score is set
    to zero only for ranking when ``coll_logit > coll_thresh``.  The score
    stored in suction_arr remains the original unmasked prediction.
    """
    obj_npts = result["obj_npts"]
    if len(obj_npts) == 0:
        return
    if not np.all(obj_npts == NUM_PT):
        raise RuntimeError("inference top-k export requires a fixed number of points per object")
    if not 1 <= top_k <= NUM_PT:
        raise ValueError(f"top_k must be in [1, {NUM_PT}], got {top_k}")

    n_objects = len(obj_npts)
    expected = n_objects * NUM_PT
    if len(result["score"]) != expected:
        raise RuntimeError(f"candidate count {len(result['score'])} != {expected}")

    scores = torch.from_numpy(result["score"].reshape(n_objects, NUM_PT))
    coll = torch.from_numpy(result["coll_logit"].astype(np.float32).reshape(n_objects, NUM_PT))
    ranking_score = scores * (coll <= coll_thresh)
    top_indices = torch.topk(ranking_score, k=top_k, dim=1, largest=True, sorted=True).indices.numpy()
    flat_indices = (
        np.arange(n_objects, dtype=np.int64)[:, None] * NUM_PT + top_indices
    ).reshape(-1)

    score = result["score"][flat_indices].astype(np.float32, copy=False)
    normal = result["normal"][flat_indices].astype(np.float32, copy=False)
    coord = result["coord"][flat_indices].astype(np.float32, copy=False)
    result["suction_arr"] = np.concatenate((score[:, None], normal, coord), axis=1)

    # Preserve everything needed to reproduce or extend later filtering and
    # evaluation without another network inference.
    result["suction_aleatoric"] = result["aleatoric"][flat_indices]
    result["suction_epistemic"] = result["epistemic"][flat_indices]
    result["suction_total_uncertainty"] = (
        result["aleatoric"][flat_indices] + result["epistemic"][flat_indices]
    ).astype(np.float32)
    result["suction_coll_logit"] = result["coll_logit"][flat_indices]
    result["suction_gt_coll"] = result["gt_coll"][flat_indices]
    result["suction_gt_seal"] = result["gt_seal"][flat_indices]
    result["suction_gt_wrench"] = result["gt_wrench"][flat_indices]
    result["suction_gt_score"] = (
        result["gt_seal"][flat_indices] * result["gt_wrench"][flat_indices]
    ).astype(np.float32)
    result["suction_obj_id"] = result["obj_id"][flat_indices]
    result["suction_anno_idx"] = result["anno_idx"][result["suction_obj_id"]]
    result["suction_candidate_idx"] = top_indices.reshape(-1).astype(np.int16)
    result["suction_rank"] = np.tile(np.arange(top_k, dtype=np.int16), n_objects)


def main():
    cfg = parse_args()
    setup_seed(cfg.seed)
    checkpoint_path = Path(cfg.checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    device = torch.device(f"cuda:{cfg.gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    model = PTCrossATT(hidden_dim=512, nhead=4).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state)
    model.eval()

    if cfg.all_splits:
        splits = ["test_seen", "test_similar", "test_novel"]
    elif cfg.splits:
        splits = list(dict.fromkeys(cfg.splits))
    else:
        splits = [cfg.split]

    run_root = Path(cfg.out_root) / cfg.run_name
    run_root.mkdir(parents=True, exist_ok=True)
    common_metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash(checkpoint_path),
        "run_name": cfg.run_name,
        "splits_requested": splits,
        "camera": cfg.camera,
        "num_pt": NUM_PT,
        "top_k": cfg.top_k,
        "inference_coll_thresh": cfg.inference_coll_thresh,
        "anno_stride": cfg.anno_stride,
        "seed": cfg.seed,
        "schema_version": 2,
        "suction_arr_columns": [
            "score", "normal_x", "normal_y", "normal_z", "point_x", "point_y", "point_z"
        ],
    }
    with open(run_root / "run_metadata.json", "w", encoding="utf-8") as stream:
        json.dump(common_metadata, stream, indent=2)

    for split in splits:
        output_dir = run_root / f"{split}_{cfg.camera}_numpt{NUM_PT}"
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata = dict(common_metadata, split=split)
        with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as stream:
            json.dump(metadata, stream, indent=2)

        allowed_scenes = list(SPLIT_SCENES[split])
        scenes = allowed_scenes
        if cfg.scenes:
            scenes = [scene for scene in cfg.scenes if scene in SPLIT_SCENES[split]]
        if not scenes:
            print(f"skip {split}: no selected scenes in {allowed_scenes[0]}..{allowed_scenes[-1]}")
            continue

        dataset = PT_dataset(cfg.dataset_root, split=split, camera=cfg.camera, use_color=False)
        print(f"\n===== {split}: scenes {scenes[0]}..{scenes[-1]} ({len(scenes)} scenes) =====")
        for scene_idx in scenes:
            save_path = output_dir / f"scene_{scene_idx:04d}.npz"
            if save_path.exists() and not cfg.overwrite:
                if saved_scene_matches(save_path, metadata):
                    print(f"skip {save_path.name} (matching completed result)")
                    continue
                print(f"recompute {save_path.name} (old or mismatched result)")
            result = collect_scene(scene_idx, dataset, model, device, cfg)
            if result is None:
                print(f"scene_{scene_idx:04d}: no objects")
                continue

            # Store compact scalar metadata in every NPZ.  Full list-valued
            # metadata and the column schema live in run_metadata.json.
            npz_metadata = {
                "checkpoint": metadata["checkpoint"],
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "run_name": metadata["run_name"],
                "split": split,
                "camera": metadata["camera"],
                "num_pt": metadata["num_pt"],
                "top_k": metadata["top_k"],
                "inference_coll_thresh": metadata["inference_coll_thresh"],
                "anno_stride": metadata["anno_stride"],
                "seed": metadata["seed"],
                "schema_version": metadata["schema_version"],
            }
            np.savez_compressed(save_path, **result, **npz_metadata)
            gt = result["gt_seal"] * result["gt_wrench"]
            print(
                f"saved {save_path}: objects={len(result['obj_npts']):,}, "
                f"candidates={len(result['score']):,}, top-k={len(result['suction_arr']):,}, "
                f"GT valid={np.isfinite(gt).mean() * 100:.2f}%"
            )


if __name__ == "__main__":
    main()
