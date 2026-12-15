"""
Collision head 정량 평가 (재학습 없이 test 예측으로)

- 후보: 필터링·NMS 이전, 물체당 1,024개 query 후보 (inference와 동일한 test_inference 샘플링)
- GT: suction/<scene>/<camera>/<ann>.npz 의 collision 라벨
  (라벨 길이가 seal_score 길이와 일치하는 annotation만 '유효'로 사용 → 로더의 padding/truncation fallback 제외)
- Positive = 충돌
- 판정 규칙 2가지를 같이 보고
    infer_rule : 실제 inference 코드 규칙. collision logit > 0.5 이면 충돌 (valid_mask = logit <= 0.5)
    prob_rule  : sigmoid(logit) >= 0.5 (= logit >= 0), 학습 코드의 판정 기준
- 지표: precision / recall / F1 (+ accuracy, AUROC, AP)

결과: results/<split>/scene_xxxx.npz (씬 단위, 끊겨도 이어서 실행 가능) → summarize 로 집계
"""
import os
import sys
import json
import argparse
import zipfile
import numpy as np
import torch
from tqdm import tqdm

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, os.path.dirname(MODEL_DIR))
os.environ.pop("BOOST_ROOT", None)
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

SPLIT_SCENES = {
    'test_seen': range(100, 130),
    'test_similar': range(130, 160),
    'test_novel': range(160, 190),
}
INFER_THR = 0.5          # inference 코드: raw logit 기준
HIST_RANGE = (-50.0, 50.0)
HIST_BINS = 10000        # logit 0.01 간격 히스토그램 (AUROC / AP / threshold sweep 용)

parser = argparse.ArgumentParser()
parser.add_argument('--split', default='all', help='all | test_seen | test_similar | test_novel | 콤마로 여러 개')
parser.add_argument('--camera', default='realsense')
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet')
parser.add_argument('--checkpoint_path', default=os.path.join(MODEL_DIR, 'runs_PT', 'latest_model.pth'))
parser.add_argument('--gpu_id', default='0')
parser.add_argument('--num_workers', type=int, default=6)
parser.add_argument('--ann_stride', type=int, default=1, help='annotation 간격 (1이면 256개 전부)')
parser.add_argument('--scenes', default=None, help='특정 씬만 (예: 100,101) - 테스트용')
parser.add_argument('--out_dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
parser.add_argument('--summarize_only', action='store_true', help='저장된 씬 결과만 집계')
cfgs = parser.parse_args()

splits = list(SPLIT_SCENES) if cfgs.split == 'all' else [s.strip() for s in cfgs.split.split(',')]


def npz_array_len(path, key):
    """npz 안 배열의 길이만 헤더에서 읽음 (데이터 로드 X)"""
    with zipfile.ZipFile(path) as zf:
        if key + '.npy' not in zf.namelist():
            return None
        with zf.open(key + '.npy') as f:
            version = np.lib.format.read_magic(f)
            shape, _, _ = np.lib.format._read_array_header(f, version)
    return int(np.prod(shape))


# ----------------------------------------------------------------------------
# 집계 / 지표
# ----------------------------------------------------------------------------
def prf(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp > 0 else float('nan')
    recall = tp / (tp + fn) if tp + fn > 0 else float('nan')
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float('nan')
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    return dict(precision=precision, recall=recall, f1=f1, accuracy=acc,
                TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))


def hist_metrics(h_pos, h_neg):
    """logit 히스토그램으로 AUROC, AP(충돌=positive) 계산 (bin 0.01 근사)"""
    # threshold를 높은 logit → 낮은 logit 순으로 내리면서 누적
    tp = np.cumsum(h_pos[::-1]).astype(np.float64)
    fp = np.cumsum(h_neg[::-1]).astype(np.float64)
    P, N = tp[-1], fp[-1]
    if P == 0 or N == 0:
        return dict(auroc=float('nan'), ap=float('nan'))
    tpr = np.concatenate([[0], tp / P])
    fpr = np.concatenate([[0], fp / N])
    auroc = float(getattr(np, 'trapezoid', getattr(np, 'trapz', None))(tpr, fpr))
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / P
    ap = float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))
    return dict(auroc=auroc, ap=ap)


def summarize():
    out = {}
    lines = ['# Collision head 정량 평가', '',
             f'- 후보: 필터링·NMS 이전 물체당 1,024개 (inference 샘플링과 동일), GT 라벨 유효 annotation만',
             f'- Positive = 충돌',
             f'- infer_rule: collision logit > {INFER_THR} (실제 inference 코드), prob_rule: sigmoid(logit) >= 0.5 (학습 코드 기준)', '']
    all_acc = None
    for split in list(SPLIT_SCENES) + ['all']:
        files = []
        if split == 'all':
            for s in SPLIT_SCENES:
                d = os.path.join(cfgs.out_dir, s)
                files += [os.path.join(d, f) for f in sorted(os.listdir(d))] if os.path.isdir(d) else []
        else:
            d = os.path.join(cfgs.out_dir, split)
            files = [os.path.join(d, f) for f in sorted(os.listdir(d))] if os.path.isdir(d) else []
        files = [f for f in files if f.endswith('.npz')]
        if not files:
            continue
        acc = None
        per_scene_f1 = {'infer_rule': [], 'prob_rule': []}
        for f in files:
            r = dict(np.load(f))
            acc = r if acc is None else {k: acc[k] + r[k] for k in acc}
            for rule in per_scene_f1:
                per_scene_f1[rule].append(prf(*r[rule])['f1'])
        res = {'num_scenes': len(files), 'num_annotations': int(acc['n_ann']),
               'num_invalid_annotations': int(acc['n_ann_invalid']),
               'num_candidates': int(acc['hist_pos'].sum() + acc['hist_neg'].sum()),
               'collision_ratio': float(acc['hist_pos'].sum() / max(acc['hist_pos'].sum() + acc['hist_neg'].sum(), 1))}
        for rule in ['infer_rule', 'prob_rule']:
            res[rule] = prf(*acc[rule])
            res[rule]['macro_f1_over_scenes'] = float(np.nanmean(per_scene_f1[rule]))
        res.update(hist_metrics(acc['hist_pos'], acc['hist_neg']))
        out[split] = res

        lines += [f'## {split}  (scenes {res["num_scenes"]}, annotations {res["num_annotations"]}, '
                  f'invalid {res["num_invalid_annotations"]}, candidates {res["num_candidates"]:,}, '
                  f'collision ratio {res["collision_ratio"]:.4f})', '',
                  '| rule | Precision | Recall | F1 | Accuracy | TP | FP | FN | TN |',
                  '|---|---|---|---|---|---|---|---|---|']
        for rule in ['infer_rule', 'prob_rule']:
            m = res[rule]
            lines.append(f'| {rule} | {m["precision"]:.4f} | {m["recall"]:.4f} | {m["f1"]:.4f} | {m["accuracy"]:.4f} | '
                         f'{m["TP"]:,} | {m["FP"]:,} | {m["FN"]:,} | {m["TN"]:,} |')
        lines += ['', f'AUROC {res["auroc"]:.4f}, AP {res["ap"]:.4f} (threshold 무관)', '']

    with open(os.path.join(cfgs.out_dir, 'summary.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    with open(os.path.join(cfgs.out_dir, 'summary.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f"saved: {os.path.join(cfgs.out_dir, 'summary.md')}, summary.json")


if cfgs.summarize_only:
    summarize()
    sys.exit(0)


# ----------------------------------------------------------------------------
# 모델 / 데이터
# ----------------------------------------------------------------------------
import random
torch.manual_seed(0); torch.cuda.manual_seed_all(0); np.random.seed(0); random.seed(0)
torch.backends.cudnn.deterministic = True

from models.My_model import PTCrossATT
from model_utils.data_loader_suctionnet import PT_dataset, unified_collate_fn

device = torch.device(f"cuda:{cfgs.gpu_id}")
torch.cuda.set_device(device)
net = PTCrossATT(hidden_dim=512, nhead=4).to(device)
checkpoint = torch.load(cfgs.checkpoint_path, map_location=device, weights_only=False)
if 'model_state_dict' in checkpoint:
    net.load_state_dict(checkpoint['model_state_dict'])
elif 'state_dict' in checkpoint:
    net.load_state_dict(checkpoint['state_dict'])
else:
    net.load_state_dict(checkpoint)
net.eval()
print(f"Model loaded: {cfgs.checkpoint_path}")


def to_device(data):
    if isinstance(data, torch.Tensor):
        return data.to(device, non_blocking=True)
    if isinstance(data, dict):
        return {k: to_device(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [to_device(d) for d in data]
    return data


class SceneDataset(torch.utils.data.Dataset):
    def __init__(self, pt_dataset, scene_idx, ann_ids):
        self.pt_dataset = pt_dataset
        self.scene_idx = scene_idx
        self.ann_ids = ann_ids

    def __len__(self):
        return len(self.ann_ids)

    def __getitem__(self, i):
        ann = self.ann_ids[i]
        scene_index = self.pt_dataset.sceneIds.index(f'scene_0{self.scene_idx}')
        label_path = self.pt_dataset.suctionnesspath[scene_index * 256 + ann]
        n_col = npz_array_len(label_path, 'collision')
        if n_col is None or n_col != npz_array_len(label_path, 'seal_score'):
            return ann, None   # GT collision 라벨이 없거나 점과 길이가 안 맞음 → 무효
        samples, _, _ = self.pt_dataset.test_inference(self.scene_idx, ann)   # 물체당 1,024개 (기존 inference와 동일)
        if len(samples) == 0:
            return ann, 'empty'
        return ann, unified_collate_fn(samples)


@torch.no_grad()
def eval_scene(pt_dataset, split, scene_idx):
    ann_ids = list(range(0, 256, cfgs.ann_stride))
    loader = torch.utils.data.DataLoader(SceneDataset(pt_dataset, scene_idx, ann_ids), batch_size=1, shuffle=False,
                                         num_workers=cfgs.num_workers, collate_fn=lambda x: x[0])
    acc = {
        'infer_rule': np.zeros(4, np.int64),   # TP, FP, FN, TN
        'prob_rule': np.zeros(4, np.int64),
        'hist_pos': np.zeros(HIST_BINS, np.int64),
        'hist_neg': np.zeros(HIST_BINS, np.int64),
        'n_ann': np.int64(0), 'n_ann_invalid': np.int64(0),
    }
    edges = torch.linspace(*HIST_RANGE, HIST_BINS + 1, device=device)
    for ann, batch in tqdm(loader, desc=f'[{split}] scene {scene_idx}', leave=False):
        if batch is None:
            acc['n_ann_invalid'] += 1
            continue
        if isinstance(batch, str):
            continue
        batch = to_device(batch)
        label = batch.pop('label')
        pick_feature = torch.cat([label['coord'], label['normal']], dim=-1)
        _, collision_logit = net(batch, pick_feature)       # 모델 forward 그대로
        logit = collision_logit.squeeze(-1).flatten()
        gt = label['collision'].flatten() > 0.5

        for rule, pred in [('infer_rule', logit > INFER_THR), ('prob_rule', torch.sigmoid(logit) >= 0.5)]:
            acc[rule] += np.array([(pred & gt).sum().item(), (pred & ~gt).sum().item(),
                                   (~pred & gt).sum().item(), (~pred & ~gt).sum().item()])
        b = torch.bucketize(logit.clamp(*HIST_RANGE), edges[1:-1])
        acc['hist_pos'] += torch.bincount(b[gt], minlength=HIST_BINS).cpu().numpy()
        acc['hist_neg'] += torch.bincount(b[~gt], minlength=HIST_BINS).cpu().numpy()
        acc['n_ann'] += 1
    return acc


if __name__ == '__main__':
    for split in splits:
        pt_dataset = PT_dataset(cfgs.dataset_root, split=split, camera=cfgs.camera, use_color=False)
        scene_list = [int(s) for s in cfgs.scenes.split(',')] if cfgs.scenes else SPLIT_SCENES[split]
        os.makedirs(os.path.join(cfgs.out_dir, split), exist_ok=True)
        for scene_idx in scene_list:
            if scene_idx not in SPLIT_SCENES[split]:
                continue
            out_path = os.path.join(cfgs.out_dir, split, f'scene_{scene_idx:04d}.npz')
            if os.path.exists(out_path):
                print(f'[{split}] scene {scene_idx} 이미 있음 → skip')
                continue
            acc = eval_scene(pt_dataset, split, scene_idx)
            np.savez(out_path + '.tmp.npz', **acc)
            os.replace(out_path + '.tmp.npz', out_path)   # 끊겨도 반쯤 쓴 파일이 남지 않도록
            m = prf(*acc['infer_rule'])
            tqdm.write(f"[{split}] scene {scene_idx}: P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} "
                       f"(ann {acc['n_ann']}, invalid {acc['n_ann_invalid']})")
    summarize()
