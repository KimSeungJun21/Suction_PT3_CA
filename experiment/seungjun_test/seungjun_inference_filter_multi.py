"""
inference 한 번으로 "물체별 불확실성 상위 x% 제외" 결과를 여러 개 dump 로 저장하는 스크립트.
- 모델/데이터 로딩, 1024점 샘플링, collision mask(logit <= 0.5), top-200 은 inference_mpt.py / inference_mpt_correct.py 와 동일
- 필터링: 물체마다 valid 점(collision logit <= 0.5) 중 total uncertainty(ale+epi) 상위 x% 를 후보에서 제외
          (물체당 최소 1점은 남김) -> 남은 점으로 기존 pipeline 그대로 top-200 저장
    base      : rank = score * valid, 저장 score = raw score                       (inference_mpt.py)
    corrected : 남은 valid 점 기준 min-max 정규화 u, score * (1 - u) * valid 를 rank/저장 (inference_mpt_correct.py)
  x = 0 이면 각각 inference_mpt.py / inference_mpt_correct.py 결과와 같음
- 대조군 base_rand: valid 점 중 무작위로 x% 제외 (난수 seed = scene * 1000 + anno, 재현 가능)
- 같은 1024점 샘플을 모든 dump 가 공유 -> 비율 간 비교가 같은 샘플 위에서 이뤄짐

저장 위치 (공식 dump 형식, eval_mpt.py / SuctionNetEval 로 바로 평가 가능):
  experiment/<dump_root>/<dump>/<split>/scene_XXXX/<camera>/suction/XXXX.npz
  기본 dump: base_f00/10/20/30/50 (불확실성 제외), base_rand_f10/20/30/50 (무작위 제외), corrected_f00

평가: experiment/seungjun_test/seungjun_eval_filter_multi.py (모든 dump 를 한 번에, 공식 eval 과 같은 결과)

사용 예:
  python experiment/seungjun_test/seungjun_inference_filter_multi.py --split test_novel
  python experiment/seungjun_test/seungjun_inference_filter_multi.py --split test_novel --scenes 160 161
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

from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn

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
parser.add_argument('--split', default='test_novel', choices=list(SPLIT_SCENES.keys()))
parser.add_argument('--camera', default='realsense', help='camera to use [realsense/kinect]')
parser.add_argument('--gpu_id', default='0', help='GPU index')
parser.add_argument('--checkpoint_path', default=str(PROJECT_DIR / 'runs_PT_original' / 'latest_model.pth'))
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet')
parser.add_argument('--dump_root', default='seungjun_filter', help='experiment/<dump_root>/<pipeline>_fXX 에 저장')
parser.add_argument('--base_fracs', type=float, nargs='*', default=[0.0, 0.1, 0.2, 0.3, 0.5],
                    help='base: 물체별로 제외할 불확실성 상위 비율 -> base_fXX')
parser.add_argument('--base_random_fracs', type=float, nargs='*', default=[0.1, 0.2, 0.3, 0.5],
                    help='base: 물체별로 무작위로 제외할 비율 (대조군) -> base_rand_fXX')
parser.add_argument('--corrected_fracs', type=float, nargs='*', default=[0.0],
                    help='corrected: 물체별로 제외할 불확실성 상위 비율 -> corrected_fXX')
parser.add_argument('--save_topk', type=int, default=200)
parser.add_argument('--coll_thresh', type=float, default=0.5)
parser.add_argument('--scenes', type=int, nargs='*', default=None, help='특정 씬만 (기본: split 전체)')
parser.add_argument('--num_workers', type=int, default=10)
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
net.eval()
print("Model loaded successfully")

DUMP_ROOT = PROJECT_DIR / 'experiment' / cfgs.dump_root
# (pipeline, 제외 방법, 비율, dump 이름)
CONFIGS = ([('base', 'unc', x, f'base_f{int(round(x * 100)):02d}') for x in cfgs.base_fracs]
           + [('base', 'rand', x, f'base_rand_f{int(round(x * 100)):02d}') for x in cfgs.base_random_fracs]
           + [('corrected', 'unc', x, f'corrected_f{int(round(x * 100)):02d}') for x in cfgs.corrected_fracs])


def to_device(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    if isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [to_device(d, device) for d in data]
    return data


class SceneInferenceDataset(torch.utils.data.Dataset):
    def __init__(self, pt_dataset, scene_idx):
        self.pt_dataset = pt_dataset
        self.scene_idx = scene_idx

    def __len__(self):
        return 256

    def __getitem__(self, anno_idx):
        samples, pick_suction_points, pick_normal_points = self.pt_dataset.test_inference(self.scene_idx, anno_idx)
        return samples, pick_suction_points, pick_normal_points, anno_idx


def removed_mask(total, valid, x):
    """물체(row)마다 valid 점 중 total 상위 round(n_valid * x) 개 (최소 1점 유지) -> True
    total 대신 난수를 넣으면 valid 점 중 무작위 제외"""
    if x <= 0:
        return torch.zeros_like(valid)
    n_valid = valid.sum(dim=1)
    n_rm = torch.minimum(torch.round(n_valid.float() * x).long(), (n_valid - 1).clamp(min=0))
    key = torch.where(valid, total, torch.full_like(total, -float('inf')))       # invalid 는 제거 대상 아님
    order = torch.argsort(key, dim=1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(total.shape[1]).expand_as(order).contiguous())
    return rank < n_rm[:, None]


def pipeline_scores(score, total, valid, keep, pipeline):
    """(rank, 저장 score). keep=False 인 점은 rank -inf 로 후보에서 제외"""
    if pipeline == 'base':
        rank, saved = score * valid.float(), score
    else:
        vk = valid & keep                                                          # 남은 valid 점 기준 정규화
        inf = torch.full_like(total, float('inf'))
        min_u = torch.where(vk, total, inf).min(dim=1, keepdim=True)[0]
        max_u = torch.where(vk, total, -inf).max(dim=1, keepdim=True)[0]
        u = ((total - min_u) / torch.clamp(max_u - min_u, min=1e-6)).clamp(0.0, 1.0)
        saved = score * (1.0 - u) * valid.float()
        rank = saved
    rank = torch.where(keep, rank, torch.full_like(rank, -float('inf')))
    return rank, saved


def suction_dir(name, scene_idx):
    return DUMP_ROOT / name / cfgs.split / f'scene_{scene_idx:04d}' / cfgs.camera / 'suction'


def scene_done(scene_idx):
    return all(len(list(suction_dir(n, scene_idx).glob('*.npz'))) == 256 for *_, n in CONFIGS)


def inference(scene_idx, valid_data):
    loader = torch.utils.data.DataLoader(SceneInferenceDataset(valid_data, scene_idx), batch_size=1, shuffle=False,
                                         num_workers=cfgs.num_workers, pin_memory=False, collate_fn=lambda x: x[0])
    for *_, n in CONFIGS:
        suction_dir(n, scene_idx).mkdir(parents=True, exist_ok=True)

    for samples, pick_suction_points, pick_normal_points, anno_idx in tqdm(loader, desc=f'Scene {scene_idx}', leave=False):
        if len(samples) == 0:
            tqdm.write(f"⚠️ No objects for scene {scene_idx}, annotation {anno_idx}")
            continue
        batch = to_device(unified_collate_fn(samples), device)
        label = batch.pop("label")
        pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
        with torch.no_grad():
            pred_score_logit, collision_score = net(batch, pick_feature)
        pred_score_logit = pred_score_logit.detach().cpu()
        pred_coll = collision_score.detach().cpu().squeeze(-1)

        units = pred_score_logit.shape[-1] // 4
        gamma, v, alpha, beta = torch.split(pred_score_logit, units, dim=-1)
        total = (beta / (alpha - 1) + beta / (v * (alpha - 1))).squeeze(-1)         # (B, N) aleatoric + epistemic
        score = gamma[:, :, 0] / 10.0
        valid = pred_coll <= cfgs.coll_thresh

        normals = np.asarray(pick_normal_points)
        points = np.asarray(pick_suction_points)
        bidx = np.arange(score.shape[0])[:, None]
        gen = torch.Generator().manual_seed(scene_idx * 1000 + int(anno_idx))           # random 제외용 (재현 가능)
        key = {'unc': total, 'rand': torch.rand(total.shape, generator=gen)}
        removed = {(m, x): removed_mask(key[m], valid, x) for _, m, x, _ in CONFIGS}
        for p, m, x, name in CONFIGS:
            rank, saved = pipeline_scores(score, total, valid, ~removed[(m, x)], p)
            top = torch.topk(rank, k=cfgs.save_topk, dim=1, largest=True, sorted=True)[1].numpy()
            arr = np.concatenate([saved.numpy()[bidx, top][..., None], normals[bidx, top], points[bidx, top]],
                                 axis=-1).reshape(-1, 7)
            np.savez(suction_dir(name, scene_idx) / f'{int(anno_idx):04d}.npz', arr)


if __name__ == "__main__":
    valid_data = PT_dataset(cfgs.dataset_root, split=cfgs.split, camera=cfgs.camera, use_color=False)
    scenes = cfgs.scenes if cfgs.scenes else list(SPLIT_SCENES[cfgs.split])
    print('configs:', [n for *_, n in CONFIGS])
    print('dump root:', DUMP_ROOT)
    for scene_idx in scenes:
        if not cfgs.overwrite and scene_done(scene_idx):
            print(f"skip scene {scene_idx} (done)")
            continue
        inference(scene_idx, valid_data)
        print(f"✅ Scene {scene_idx} saved")
