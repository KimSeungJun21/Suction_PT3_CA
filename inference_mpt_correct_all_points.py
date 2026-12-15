"""
inference_mpt_correct_all.py 의 '모든 점' 버전
- 물체당 1024개 랜덤 샘플링 대신, 물체(seg mask)의 모든 점에 대해 score/collision 예측
- seen / similar / novel 을 한 번에 순서대로 inference (--split all)
- 결과는 experiment/<dump_dir>/<split>/scene_xxxx/<camera>/suction/xxxx.npz
  (기존 mpt_evidence_correct_10 과 구분되도록 dump_dir 기본값 분리)
"""
import os
import sys
import argparse
import numpy as np
import torch
import time
import pickle
import csv
import json
import uuid
from pathlib import Path
current_file_path = Path(__file__).resolve()
path = Path(current_file_path)
work_path = str(path.parent.parent)
sys.path.insert(0, work_path)
from tqdm import tqdm
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

# Add paths for MPT model
os.environ.pop("BOOST_ROOT", None)

# Pointcept 라이브러리 경로 설정
pointcept_path = os.environ.get('POINTCEPT_PATH', None)
if pointcept_path is None:
    pointcept_path = "/home/seungjun/My_ws/task/PointTransformer/Pointcept"

if os.path.exists(pointcept_path):
    sys.path.insert(0, pointcept_path)
    print(f"Pointcept path: {pointcept_path}")
else:
    print(f"Warning: Pointcept path not found: {pointcept_path}")
    print("Please set POINTCEPT_PATH environment variable or ensure Pointcept-main is in MPT_cross_attention/")
from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn
from torch_cluster import fps
from torch.nn.attention import sdpa_kernel, SDPBackend


import random
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(0)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
default_path = os.path.join(BASE_DIR, 'runs_PT', 'latest_model.pth')

SPLIT_SCENES = {
    'test': range(100, 190),
    'test_seen': range(100, 130),
    'test_similar': range(130, 160),
    'test_novel': range(160, 190),
}


parser = argparse.ArgumentParser()
parser.add_argument('--split', default='all',
                    help='all(=test_seen,test_similar,test_novel) | test_seen | test_similar | test_novel | test | 콤마로 여러 개')
parser.add_argument('--camera', default='realsense', help='camera to use [default: realsense]')
parser.add_argument('--dump_dir', default='mpt_evidence_correct_allpoints_top200_timed', help='where to save')
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default=default_path, help='path to checkpoint')
parser.add_argument('--seg_model', default='uoais', help='segmentation model [uois/uoais]')
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet', help='where dataset is')
parser.add_argument('--chunk_size', type=int, default=8192, help='물체 하나의 query 점을 몇 개씩 나눠서 forward 할지 (GPU 메모리에 맞게)')
parser.add_argument('--top_k', type=int, default=200, help='전체 점 추론 후 물체당 저장할 점 개수, -1이면 모든 점 저장')
parser.add_argument('--scenes', type=int, nargs='+', help='지정한 scene만 실행 (예: 160)')
parser.add_argument('--annos', type=int, nargs='+', help='지정한 annotation만 실행 (예: 0 1 2)')
parser.add_argument('--num_workers', type=int, default=12, help='DataLoader workers (CPU 전처리)')
parser.add_argument('--save_workers', type=int, default=2, help='npz 저장용 백그라운드 스레드 수')
parser.add_argument('--skip_existing', action='store_true', help='이미 저장된 npz는 건너뛰고 이어서 실행')
parser.add_argument('--save_raw', action='store_true',
                    help='suction npz 대신 모든 점의 raw 출력(gamma, nu, alpha, beta, collision logit)+좌표/normal 을 '
                         'raw/xxxx.npz(압축)로 저장 → ablation variant 점수는 ablation_scores.py / eval_mpt_safe.py --variant 로 계산')
parser.add_argument('--sample_1024', action='store_true',
                    help='모든 점 대신 기존 1024 inference와 같이 물체당 1024개 샘플링 (test_inference 기본 모드), '
                         'forward도 원본 net(inputs, pick_feature) 그대로')
cfgs = parser.parse_args()
if cfgs.chunk_size < 1 or cfgs.num_workers < 0 or cfgs.save_workers < 1 or cfgs.top_k == 0 or cfgs.top_k < -1:
    parser.error('chunk_size/save_workers > 0, num_workers >= 0, top_k > 0 or -1 required')
if cfgs.annos and any(a < 0 or a > 255 for a in cfgs.annos):
    parser.error('annos must be in [0, 255]')
RUN_ID = uuid.uuid4().hex[:12]
print(cfgs)

device = torch.device("cuda:{}".format(cfgs.gpu_id) if torch.cuda.is_available() else "cpu")
camera = cfgs.camera
dataset_root = cfgs.dataset_root
checkpoint_path = cfgs.checkpoint_path
seg_model = cfgs.seg_model

if seg_model not in ['uoais', 'uois']:
    raise ValueError('unsupported segmentation model: ' + seg_model)

if cfgs.split == 'all':
    splits = ['test_seen', 'test_similar', 'test_novel']
else:
    splits = [s.strip() for s in cfgs.split.split(',')]
for s in splits:
    if s not in SPLIT_SCENES:
        raise ValueError('invalid split: ' + s)

dump_dir = os.path.join('experiment', cfgs.dump_dir)
OUT_SUBDIR = 'raw' if cfgs.save_raw else 'suction'
if device.type == 'cuda':
    torch.cuda.set_device(device)

# Load MPT model
print(f"Loading model from {checkpoint_path}")
net = PTCrossATT(hidden_dim=512, nhead=4)
net.to(device)

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=device,weights_only=False)
    if 'model_state_dict' in checkpoint:
        net.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        net.load_state_dict(checkpoint['state_dict'])
    else:
        net.load_state_dict(checkpoint)
    print("Model loaded successfully")
else:
    raise FileNotFoundError(checkpoint_path)

net.eval()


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


@torch.no_grad()
def predict_all_points(net, inputs, pick_feats, chunk_size, timing=None):
    """
    PTCrossATT.forward 와 같은 연산이지만,
    scene/target encoder는 annotation당 1번만 돌리고 query(모든 점)는 물체별로 chunk 단위로 forward.
    (query 점끼리는 서로 attention 하지 않으므로 chunk로 나눠도 결과 동일)

    pick_feats: 물체별 (N_b, 6) tensor list (transform된 coord + normal)
    return: 물체별 edl 출력 (N_b, 4), collision logit (N_b, 1) list
    """
    # CUDA events measure shared encoding and each object's query stage separately.
    # Event values are read only after the entire frame has finished.
    events = []
    def mark():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)
    if timing is not None:
        mark()
    total_pcd = inputs['scene']
    target_pcd = inputs['target']
    scene_out = net.scene_PT(total_pcd)
    target_feature = net.target_PT(target_pcd).feat  # (B, 256)
    batch_idx = total_pcd['batch']

    combined_feat = torch.cat([scene_out.feat, target_feature[batch_idx]], dim=-1)
    updated_flat_scene = net.scene_context_fusion(combined_feat)
    scene_coord_flat = total_pcd['coord']

    target_k = 128
    target_K_fps = 6400
    edl_list, coll_list = [], []
    if timing is not None:
        mark()

    for b, pick_b in enumerate(pick_feats):
        mask = (batch_idx == b)
        scene_feat_b = updated_flat_scene[mask]
        scene_xyz_b = scene_coord_flat[mask]
        N_b = scene_feat_b.shape[0]
        target_b = target_feature[b:b + 1]  # (1, 256)

        # 🔥 collision CA의 Key/Value(FPS 다운샘플)는 물체당 1번만 계산해서 모든 chunk가 공유
        actual_K = min(target_K_fps, N_b)
        fps_idx = fps(scene_xyz_b, ratio=actual_K / N_b)
        down_scene_feat = scene_feat_b[fps_idx].unsqueeze(0)  # (1, K, 64)

        shared_base = {
            'updated_flat_scene': scene_feat_b,
            'scene_coord_flat': scene_xyz_b,
            'batch_idx': torch.zeros(N_b, dtype=torch.long, device=scene_feat_b.device),
            'target_feature': target_b,
            'flat_scene_feat_device': scene_feat_b.device,
        }

        edl_chunks, coll_chunks = [], []
        for s in range(0, pick_b.shape[0], chunk_size):
            pick = pick_b[s:s + chunk_size].unsqueeze(0)  # (1, Q, 6)
            pick_xyz = pick[0, :, :3]
            Q = pick.shape[1]

            # KNN (forward 와 동일: Top-128, 부족하면 마지막 인덱스로 패딩)
            dist = torch.cdist(pick_xyz, scene_xyz_b)
            k = min(target_k, N_b)
            _, knn_idx = torch.topk(dist, k=k, largest=False, dim=-1)
            if k < target_k:
                knn_idx = torch.cat([knn_idx, knn_idx[:, -1:].repeat(1, target_k - k)], dim=-1)

            encoded_pick = net.pick_proj(pick)
            shared_data = dict(shared_base, knn_indices=knn_idx.unsqueeze(0), raw_pick_feature=pick)

            # score: 모델의 score_predict 그대로 사용
            score_out = net.score_predict(encoded_pick, shared_data)

            # collision: collision_predict 와 동일, FPS 결과만 캐시된 것 사용
            neighbor_with_pos = torch.cat([scene_feat_b[knn_idx], scene_xyz_b[knn_idx] - pick_xyz.unsqueeze(1)], dim=-1)
            area_context = torch.max(net.point_mlp_for_coll(neighbor_with_pos), dim=1)[0].unsqueeze(0)  # (1, Q, 256)
            col_query = net.query_fusion(torch.cat([area_context, target_b.unsqueeze(1).expand(-1, Q, -1), encoded_pick], dim=-1))
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                attn_output, _ = net.cross_attn(query=col_query, key=down_scene_feat, value=down_scene_feat, need_weights=False)

            edl_chunks.append(net.evidential_head(score_out)[0])
            coll_chunks.append(net.collision_head(attn_output)[0])

        edl_list.append(torch.cat(edl_chunks, dim=0))
        coll_list.append(torch.cat(coll_chunks, dim=0))
        if timing is not None:
            mark()

    if timing is not None:
        events[-1].synchronize()
        timing['encoder_s'] = events[0].elapsed_time(events[1]) / 1000
        timing['query_s'] = [events[i].elapsed_time(events[i + 1]) / 1000
                             for i in range(1, len(events) - 1)]
    return edl_list, coll_list


def calibrated_score(edl_out, coll_out):
    """
    inference_mpt_correct_all.py 와 동일한 후처리 (물체 1개 단위)
    edl_out: (N, 4) [gamma, v, alpha, beta], coll_out: (N, 1)
    """
    gamma, v, alpha, beta = torch.split(edl_out, 1, dim=-1)
    aleatoric = beta / (alpha - 1)
    epistemic = beta / (v * (alpha - 1))
    total_uncertainty = (aleatoric + epistemic).squeeze(-1)  # (N,)

    valid_mask = (coll_out.squeeze(-1) <= 0.5)
    if not valid_mask.any():
        return torch.zeros_like(total_uncertainty)
    # Collision이 없는 포인트들 사이에서만 Min/Max 추출
    inf_tensor = torch.full_like(total_uncertainty, float('inf'))
    min_unc = torch.where(valid_mask, total_uncertainty, inf_tensor).min()
    max_unc = torch.where(valid_mask, total_uncertainty, -inf_tensor).max()
    denom = torch.clamp(max_unc - min_unc, min=1e-6)

    normalized_uncertainty = torch.clamp((total_uncertainty - min_unc) / denom, 0.0, 1.0)

    base_scores = gamma.squeeze(-1) / 10.0
    # Uncertainty가 높을수록 점수를 깎음 (곱하기 방식)
    calibrated_scores = base_scores * (1.0 - 1.0 * normalized_uncertainty)
    # Collision인 곳은 0점 처리
    return calibrated_scores * valid_mask.float()


class SplitInferenceDataset(torch.utils.data.Dataset):
    """split 전체 (scene, anno) 를 하나의 Dataset으로 → DataLoader worker를 씬마다 새로 띄우지 않음"""
    def __init__(self, pt_dataset, scene_list, split, skip_existing=False):
        self.pt_dataset = pt_dataset
        self.items = [(s, a) for s in scene_list for a in (cfgs.annos or range(256))
                      if cfgs.scenes is None or s in cfgs.scenes]
        if skip_existing:
            # 이어서 실행: 이미 저장된 npz는 건너뜀
            n_total = len(self.items)
            self.items = [(s, a) for s, a in self.items
                          if not os.path.exists(os.path.join(dump_dir, split, 'scene_%04d' % s, camera, OUT_SUBDIR, '%04d.npz' % a))]
            print(f"[{split}] skip_existing: {n_total - len(self.items)}개 건너뜀, {len(self.items)}개 남음")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        load_start = time.perf_counter()
        scene_idx, anno_idx = self.items[i]
        if cfgs.sample_1024:
            try:
                samples, pick_suction_points, pick_normal_points = self.pt_dataset.test_inference(scene_idx, anno_idx)
            except ValueError:   # 물체가 하나도 없으면 로더의 np.stack 이 실패
                samples = []
            else:
                pick_suction_points = list(pick_suction_points.numpy())   # (B,1024,3) → 물체별 list
                pick_normal_points = list(pick_normal_points.numpy())
        else:
            samples, pick_suction_points, pick_normal_points = self.pt_dataset.test_inference(scene_idx, anno_idx, all_points=True)
        if len(samples) == 0:
            return scene_idx, anno_idx, None, None, None, None, time.perf_counter() - load_start
        # 💡 collate / pick feature 생성까지 worker에서 처리 (메인 프로세스는 GPU에만 집중)
        # 물체마다 점 개수가 달라 query는 따로 모으고, scene/target만 collate
        pick_feats = [torch.from_numpy(np.concatenate([q['coord'], q['normal']], axis=-1)).float() for _, q in samples]
        batch = unified_collate_fn([(item, {}) for item, _ in samples])
        batch.pop("label")
        return scene_idx, anno_idx, batch, pick_feats, pick_suction_points, pick_normal_points, time.perf_counter() - load_start


def save_suction(path, scores, lengths, pick_suction_points, pick_normal_points, top_k):
    """백그라운드 스레드에서 실행: 물체별 [score, normal(3), point(3)] 조립 후 저장 (기존 포맷과 동일)"""
    suction_list = []
    for sc, points, normals in zip(np.split(scores, np.cumsum(lengths)[:-1]), pick_suction_points, pick_normal_points):
        if top_k > 0:
            idx = np.argsort(-sc)[:top_k]
            sc, normals, points = sc[idx], normals[idx], points[idx]
        suction_list.append(np.concatenate([sc[:, None], normals, points], axis=-1).astype(np.float32))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, np.concatenate(suction_list, axis=0))


def save_raw(path, edl, coll_logit, pick_suction_points, pick_normal_points):
    """백그라운드 스레드에서 실행: 모든 점의 모델 raw 출력 + 좌표/normal 저장 (물체 순서대로 이어붙임, 압축)"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp,
                        points=np.concatenate(pick_suction_points).astype(np.float32),
                        normals=np.concatenate(pick_normal_points).astype(np.float32),
                        gamma=edl[:, 0], nu=edl[:, 1], alpha=edl[:, 2], beta=edl[:, 3],
                        coll_logit=coll_logit,
                        obj_len=np.array([len(p) for p in pick_suction_points], dtype=np.int32))
    os.replace(tmp, path)   # 끊겨도 반쯤 쓴 파일이 남지 않도록 (skip_existing 안전)


def save_with_metrics(save_fn, args, row, objects):
    start = time.perf_counter()
    save_fn(*args)
    row['selection_save_s'] = time.perf_counter() - start
    return row, objects


def record_metrics(result):
    row, objects = result
    metrics_dir = os.path.join(dump_dir, 'timing')
    os.makedirs(metrics_dir, exist_ok=True)
    for filename, rows in [('frames.csv', [row]), ('objects.csv', objects)]:
        if not rows:
            continue
        path = os.path.join(metrics_dir, filename)
        needs_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, 'a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            if needs_header:
                writer.writeheader()
            writer.writerows(rows)


def dump_scene_stats(split, scene_idx, stats):
    """한 Scene이 끝난 후 소요 시간(infer_time.pkl) 저장"""
    if len(stats['infer_time']) == 0:
        print(f"\n⚠️ Scene {scene_idx}에 유효한 물체가 없었습니다.")
        return
    result_dict = {k: np.array(v) for k, v in stats.items()}
    time_dump_dir = os.path.join(dump_dir, split, 'scene_%04d' % scene_idx, camera)
    os.makedirs(time_dump_dir, exist_ok=True)
    with open(os.path.join(time_dump_dir, 'infer_time.pkl'), 'wb') as file:
        pickle.dump(result_dict, file)
    tqdm.write(f"✅ [{split}] Scene {scene_idx} 완료! 물체 1개당 {np.mean(stats['infer_time']):.4f}초, "
               f"annotation 1개당 {np.mean(stats['anno_time']):.4f}초, 평균 점 개수 {np.mean(stats['num_points']):.0f}")


def inference_split(split, valid_data, saver):
    infer_dataset = SplitInferenceDataset(valid_data, SPLIT_SCENES[split], split, skip_existing=cfgs.skip_existing)
    infer_loader = torch.utils.data.DataLoader(
        infer_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=cfgs.num_workers,
        prefetch_factor=4 if cfgs.num_workers else None,
        pin_memory=False,
        collate_fn=lambda x: x[0] # batch 중첩 방지
    )
    pending = []
    cur_scene, stats = None, None

    for scene_idx, anno_idx, batch, pick_feats, pick_suction_points, pick_normal_points, load_s in tqdm(infer_loader, desc=f"[{split}]"):
        if scene_idx != cur_scene:
            if cur_scene is not None:
                dump_scene_stats(split, cur_scene, stats)
            cur_scene, stats = scene_idx, {'infer_time': [], 'anno_time': [], 'num_points': []}

        if batch is None:
            tqdm.write(f"⚠️ No objects for scene {scene_idx}, annotation {anno_idx}")
            continue
        num_objects = len(pick_feats) # 현재 장면에 있는 물체(Instance) 개수

        lengths = [len(p) for p in pick_suction_points]
        scene_counts = torch.bincount(batch['scene']['batch'], minlength=num_objects).tolist()
        target_counts = torch.bincount(batch['target']['batch'], minlength=num_objects).tolist()
        torch.cuda.synchronize(device)
        transfer_start = time.perf_counter()

        inputs = to_device(batch, device)
        pick_feats = to_device(pick_feats, device)

        torch.cuda.synchronize(device)
        transfer_s = time.perf_counter() - transfer_start
        start_time = time.perf_counter()
        timing = {}

        if cfgs.sample_1024:
            with torch.no_grad():   # 기존 1024 inference와 동일한 forward (전체 물체를 한 배치로)
                edl, coll = net(inputs, torch.stack(pick_feats))
            edl_list, coll_list = list(edl), list(coll)
        else:
            edl_list, coll_list = predict_all_points(net, inputs, pick_feats, cfgs.chunk_size, timing)
        torch.cuda.synchronize(device)
        forward_s = time.perf_counter() - start_time
        post_start = time.perf_counter()
        if cfgs.save_raw:
            edl = torch.cat(edl_list).cpu().numpy()                      # (sum N_b, 4) gamma, nu, alpha, beta
            scores = torch.cat(coll_list).squeeze(-1).cpu().numpy()     # (sum N_b,) collision logit
        else:
            scores = torch.cat([calibrated_score(e, c) for e, c in zip(edl_list, coll_list)]).cpu().numpy()  # (sum N_b,)

        collision_counts = [int((c <= 0.5).sum().item()) for c in coll_list]
        post_s = time.perf_counter() - post_start
        total_anno_time = time.perf_counter() - start_time
        stats['infer_time'].append(total_anno_time / num_objects)
        stats['anno_time'].append(total_anno_time)
        stats['num_points'].append(len(scores))

        row = dict(run_id=RUN_ID, split=split, scene_idx=scene_idx, anno_idx=anno_idx,
                   first_forward=int(not getattr(inference_split, 'has_forwarded', False)),
                   mode='sample_1024' if cfgs.sample_1024 else 'all_points',
                   num_objects=num_objects, query_points=sum(lengths),
                   object_points_min=min(lengths), object_points_max=max(lengths),
                   collision_valid_points=sum(collision_counts),
                   saved_points=sum(lengths) if cfgs.save_raw or cfgs.top_k < 0 else sum(min(n, cfgs.top_k) for n in lengths),
                   load_preprocess_s=load_s, transfer_s=transfer_s, forward_s=forward_s,
                   shared_encoder_s=timing.get('encoder_s', ''), postprocess_copy_s=post_s)
        inference_split.has_forwarded = True
        objects = []
        for b, (n, points) in enumerate(zip(lengths, pick_suction_points)):
            obj = dict(run_id=RUN_ID, split=split, scene_idx=scene_idx, anno_idx=anno_idx,
                       object_index=b, query_points=n, scene_encoder_points=scene_counts[b],
                       target_encoder_points=target_counts[b], collision_valid_points=collision_counts[b],
                       saved_points=n if cfgs.save_raw or cfgs.top_k < 0 else min(n, cfgs.top_k),
                       query_chunks=(n + cfgs.chunk_size - 1) // cfgs.chunk_size if not cfgs.sample_1024 else '',
                       query_stage_s=timing['query_s'][b] if timing else '')
            for axis, lo, hi in zip('xyz', points.min(axis=0), points.max(axis=0)):
                obj[axis + '_min_m'], obj[axis + '_max_m'] = float(lo), float(hi)
            objects.append(obj)

        # 💾 조립/저장은 백그라운드 스레드로 넘기고 GPU는 바로 다음 annotation 처리
        path = os.path.join(dump_dir, split, 'scene_%04d' % scene_idx, camera, OUT_SUBDIR, '%04d.npz' % anno_idx)
        if cfgs.save_raw:
            args = (path, edl, scores, pick_suction_points, pick_normal_points)
            pending.append(saver.submit(save_with_metrics, save_raw, args, row, objects))
        else:
            args = (path, scores, lengths, pick_suction_points, pick_normal_points, cfgs.top_k)
            pending.append(saver.submit(save_with_metrics, save_suction, args, row, objects))
        while len(pending) > 8:  # 저장이 밀려서 메모리가 쌓이지 않도록
            record_metrics(pending.pop(0).result())

    for f in pending:
        record_metrics(f.result())
    if cur_scene is not None:
        dump_scene_stats(split, cur_scene, stats)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(os.path.join(dump_dir, 'timing'), exist_ok=True)
    with open(os.path.join(dump_dir, 'timing', f'run_{RUN_ID}.json'), 'w') as file:
        json.dump(dict(vars(cfgs), run_id=RUN_ID, torch_version=torch.__version__,
                       gpu=torch.cuda.get_device_name(device),
                       timing_note='forward_s: synchronized wall time, excluding transfer/postprocess/save; '
                       'query_stage_s: CUDA-event object query stage, excluding shared encoder; '
                       'load/save overlap with other frames. first_forward includes cold-start overhead.'), file, indent=2)
    with ThreadPoolExecutor(max_workers=cfgs.save_workers) as saver:
        for split in splits:
            print(f"========== {split} ==========")
            valid_data = PT_dataset(dataset_root, split=split, camera=camera, use_color=False)
            inference_split(split, valid_data, saver)
