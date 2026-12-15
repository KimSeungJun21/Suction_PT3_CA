"""
실제 평가 방식(inference_mpt(_correct).py -> eval_mpt.py / suctionnetAPI eval_suction, eval_scene)을 따르는
"inference 단계 불확실성 필터링" Sparsification curve.
입력 (둘 중 하나)
  --cache_dirs : analyze_nms_error_uncertainty.py --exclude_pred_collision 캐시 (scene_XXXX/samples.csv.gz)
                 -> 모든 샘플 점의 GT 가 이미 있음 (oracle 가능)
  --data_dirs  : seungjun_collect_score_range.py --num_pt 1024 결과 (coord/normal 포함 scene_XXXX.npz)
                 -> 모든 설정에서 평가 목록(NMS -> GT 물체별 top-10)에 한 번이라도 들어간 점만 골라
                    suctionnetAPI 공식 함수(collision_detection, get_suction_score)로 GT 계산 (빠름, oracle 없음)
                 -> predicted collision 처리도 inference 코드 그대로: base 는 score*(coll<=0.5) 로 top-200, 저장 score 는 원래 값
                    / corrected 는 score*(1-u_norm)*(coll<=0.5)

frame(view) 마다, 필터링 비율 x (기본 0%, 10%, ..., 90%) 에 대해
  0) [필터링] 물체(예측 instance)마다 점들을 정렬해서 앞에서부터 x% 제거  -> inference 에서 top-200 뽑기 전에 제거하는 것과 같음
       uncertainty : raw total 불확실성(aleatoric + epistemic)이 큰 점부터 제거
                     (물체 안에서 u_norm 은 raw 의 min-max 변환이라 순서가 같음 -> u_norm 기준 필터링과 결과 동일)
       random      : 무작위로 제거 (n_random seed)
       oracle      : GT 가 낮은 점부터 제거 (참고용, --cache_dirs 에서만, _v2 그림에는 없음)
  1) 후보 점수 (남은 점으로 계산)
       base      : score = gamma/10                                   (inference_mpt.py)
       corrected : score = gamma/10 * (1 - u_norm)                    (inference_mpt_correct.py, u_norm 은 남은 점들 안에서 물체별 min-max)
     (캐시는 predicted collision (raw <= 0.5) 을 이미 제외한 점들 -> inference 의 *valid_mask 와 동일)
  2) 물체별 top-200                                                   -> npz 로 저장되는 후보
  3) NMS(0.02 m, 181 deg)                                             -> eval_suction
  4) GT 물체에 할당 후 GT 물체별 top-10                                -> eval_suction.topk_suctions(k=10)
  5) GT = smoothness * wrench, 충돌이면 0 / score 순 정렬              -> eval_scene
  6) 공식 AP: k=1..50, threshold 0.2/0.4/0.6/0.8 에서 (top-k 중 GT>=th 개수)/k 평균 -> AP_top50, AP_top1
  -> 필터링된 점 대신 다른 점이 NMS / top-10 에 들어오므로, 공식 AP 를 그대로 metric 으로 사용
  AURG = ∫(uncertainty 곡선 - random 곡선) dx  (>0 이면 random 보다 좋음)

출력 (기본: experiment/seungjun_test/uncertainty_analysis/eval_sparsification/)
  summary_eval_sparsification.txt / .json, eval_sparsification.csv (frame 평균 곡선), reproduced_ap.csv (x=0, 씬별)
  fig_e1_eval_sparsification_<label>.png    : 행 = base / corrected, 열 = AP_top50 / AP_top1 (oracle 포함)
  fig_e1_eval_sparsification_<label>_v2.png : 위와 같고 oracle 없이 y 축 확대
  fig_e2_gain_over_random.png               : (uncertainty - random) AP 곡선, split / 파이프라인 비교

사용 예:
  python experiment/seungjun_test/seungjun_eval_sparsification.py \\
      --cache_dirs experiment/nms_error_uncertainty/test_novel/realsense/pred_noncollision_raw_le_0p5 \\
      --labels novel
  python experiment/seungjun_test/seungjun_eval_sparsification.py \\
      --data_dirs experiment/seungjun_test/score_range/test_novel_realsense_numpt1024 --labels novel --resume
"""
import os
import json
import glob
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from suctionnetAPI.suction import SuctionGroup

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
src = parser.add_mutually_exclusive_group(required=True)
src.add_argument('--cache_dirs', nargs='+', help='scene_XXXX/samples.csv.gz 폴더 (split 별)')
src.add_argument('--data_dirs', nargs='+', help='seungjun_collect_score_range.py 결과 폴더 (coord 포함, split 별)')
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet', help='--data_dirs: GT 계산용')
parser.add_argument('--camera', default=None, help='--data_dirs: 기본은 폴더 이름에서 (realsense/kinect)')
parser.add_argument('--coll_thresh', type=float, default=0.5, help='--data_dirs: inference 와 같이 coll_logit <= thresh 를 valid')
parser.add_argument('--resume', action='store_true', help='--data_dirs: out_dir/per_scene 에 저장된 씬 결과 재사용')
parser.add_argument('--labels', nargs='*', default=None)
parser.add_argument('--out_dir', default=str(SEUNGJUN_TEST_DIR / 'uncertainty_analysis' / 'eval_sparsification'))
parser.add_argument('--pool_all', action='store_true',
                    help='입력 split의 모든 frame을 합친 aggregate 결과도 계산')
parser.add_argument('--aggregate_label', default='all_splits', help='--pool_all 결과 label')
parser.add_argument('--pipelines', nargs='+', default=['base', 'corrected'], choices=['base', 'corrected'])
parser.add_argument('--corr_weight', type=float, default=1.0, help='corrected: score * (1 - w * u_norm), inference_mpt_correct.py 는 1.0')
parser.add_argument('--fracs', type=float, nargs='+', default=[round(v, 2) for v in np.arange(0, 0.91, 0.1)],
                    help='물체별로 제거할 점 비율')
parser.add_argument('--save_topk', type=int, default=200, help='inference 가 물체별로 저장하는 후보 수')
parser.add_argument('--eval_obj_topk', type=int, default=10, help='eval_suction 의 GT 물체별 top-k')
parser.add_argument('--nms_distance', type=float, default=0.02)
parser.add_argument('--nms_angle_deg', type=float, default=181.0)
parser.add_argument('--n_random', type=int, default=3, help='random 필터링 seed 수 (계산량 큼)')
parser.add_argument('--workers', type=int, default=8, help='씬 단위 병렬 프로세스 수')
cfgs = parser.parse_args()
MODE = 'cache' if cfgs.cache_dirs else 'npz'
IN_DIRS = cfgs.cache_dirs or cfgs.data_dirs
if cfgs.labels:
    labels = cfgs.labels
elif MODE == 'cache':
    labels = [Path(d.rstrip('/')).parent.parent.name for d in IN_DIRS]
else:
    labels = [Path(d.rstrip('/')).name for d in IN_DIRS]
assert len(labels) == len(IN_DIRS)
os.makedirs(cfgs.out_dir, exist_ok=True)

THRESH = np.array([0.2, 0.4, 0.6, 0.8])
TOP_K = 50
FRACS = np.array(sorted(set(cfgs.fracs)))
METRICS = ['AP_top50', 'AP_top1']
METHODS = ['uncertainty', 'oracle'] + [f'random{r}' for r in range(cfgs.n_random)]
SHOW_METHODS = ['uncertainty', 'random', 'oracle']
PIPE_NAMES = {'base': 'base (score)', 'corrected': f'corrected (score·(1−{cfgs.corr_weight:g}·u_norm))'}
COLS = ['scene_id', 'ann_id', 'source_instance_index', 'pred_score', 'total',
        'normal_x', 'normal_y', 'normal_z', 'point_x', 'point_y', 'point_z', 'gt_object_index', 'gt_score']

# ---------------------------------------------------------------- style
C_UNC = '#2a78d6'
SPLIT_COLORS = ['#2a78d6', '#eb6834', '#1baf7a']
INK, INK_2, INK_3, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
plt.rcParams.update({
    'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb',
    'axes.edgecolor': INK_2, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.size': 10, 'axes.titlesize': 11, 'legend.frameon': False,
})


# ---------------------------------------------------------------- eval pipeline
def per_group_topk(values, group, k):
    """group 별 values 상위 k 개 index"""
    order = np.lexsort((-values, group))
    g = group[order]
    rank = np.arange(len(order)) - np.searchsorted(g, g, side='left')
    return order[rank < k]


def rank_in_group(key, group, tie):
    """group 안에서 key 오름차순 순위 (0 = 먼저 제거)"""
    order = np.lexsort((tie, key, group))
    g = group[order]
    r = np.empty(len(key), np.int64)
    r[order] = np.arange(len(order)) - np.searchsorted(g, g, side='left')
    return r


def frame_ap(gt):
    """eval_scene 과 동일한 (TOP_K, 4) accuracy"""
    acc = np.zeros((TOP_K, len(THRESH)))
    if len(gt) == 0:
        return acc
    cs = np.cumsum(gt[:, None] >= THRESH[None, :], axis=0)
    for k in range(TOP_K):
        acc[k] = cs[min(k, len(gt) - 1)] / (k + 1)
    return acc


def normalize_valid_per_instance(total, inst, valid):
    """inference_mpt_correct.py: 물체별로 valid(predicted noncollision) 점들 안에서 min-max, clamp(0,1), denom>=1e-6"""
    u = np.zeros_like(total)
    for i in np.unique(inst):
        m = inst == i
        mv = m & valid
        if not mv.any():
            continue
        t = total[mv]
        u[m] = np.clip((total[m] - t.min()) / max(t.max() - t.min(), 1e-6), 0.0, 1.0)
    return u


def build_list(fr, keep, pipeline):
    """Return final eval-list indices and the number surviving NMS.

    Only predicted-noncollision candidates can enter top-k.  This is stricter
    than multiplying invalid scores by zero, which can accidentally select an
    invalid point when a valid predicted score is negative.
    """
    idx = np.flatnonzero(keep & fr['valid'])
    if len(idx) == 0:
        return np.zeros(0, np.int64), 0
    inst, s, valid = fr['inst'][idx], fr['pred_score'][idx], fr['valid'][idx]
    if pipeline == 'base':                                                            # inference_mpt.py
        rank, saved = s * valid, s
    else:                                                                             # inference_mpt_correct.py
        saved = s * (1.0 - cfgs.corr_weight * normalize_valid_per_instance(fr['total'][idx], inst, valid)) * valid
        rank = saved
    sel = per_group_topk(rank, inst, cfgs.save_topk)                                  # 물체별 top-200
    rows = np.column_stack((saved[sel], fr['normal'][idx[sel]], fr['point'][idx[sel]], sel)).astype(np.float64)
    kept = SuctionGroup(rows).nms(cfgs.nms_distance, np.deg2rad(cfgs.nms_angle_deg)).suction_group_array
    sel = kept[:, 7].astype(np.int64)                                                 # NMS
    n_after_nms = len(sel)
    sel = sel[per_group_topk(saved[sel], fr['gt_obj'][idx[sel]], cfgs.eval_obj_topk)]  # GT 물체별 top-10
    sel = sel[np.argsort(-saved[sel], kind='stable')]
    return idx[sel], n_after_nms


def list_metrics(gt, pred, n_after_nms):
    acc = frame_ap(gt)
    gt = np.asarray(gt)
    pred = np.asarray(pred)
    finite = np.isfinite(gt) & np.isfinite(pred)
    abs_error_sum = float(np.abs(pred[finite] - gt[finite]).sum())
    return acc[:TOP_K].mean(), acc[:1].mean(), len(gt), abs_error_sum, n_after_nms, int(finite.sum())


def filter_ranks(fr, rng, with_oracle):
    """방법별 물체 안 제거 순위 (valid 점만 대상, invalid 점은 항상 남김) 와 물체별 valid 점 수"""
    n = len(fr['pred_score'])
    valid = fr['valid']
    inv = np.unique(fr['inst'], return_inverse=True)[1]
    n_valid = np.bincount(inv, weights=valid.astype(float)).astype(np.int64)[inv]
    tie = rng.random(n)
    big = np.where(valid, 0.0, np.inf)                                                # invalid 점은 맨 뒤
    ranks = {'uncertainty': rank_in_group(-fr['total'] + big, fr['inst'], tie)}
    if with_oracle:
        # MAE oracle: 실제 절대오차가 큰 후보부터 제거. GT가 없는 점은 제거 우선순위의 맨 뒤.
        oracle_error = np.abs(fr['pred_score'] - fr['gt'])
        oracle_key = np.where(valid & np.isfinite(oracle_error), -oracle_error, np.inf)
        ranks['oracle'] = rank_in_group(oracle_key, fr['inst'], tie)
    for r in range(cfgs.n_random):
        ranks[f'random{r}'] = rank_in_group(rng.random(n) + big, fr['inst'], tie)
    return ranks, n_valid


def keep_mask(rank, n_valid, x):
    n_rm = np.minimum(np.round(n_valid * x).astype(np.int64), np.maximum(n_valid - 1, 0))  # 물체당 최소 1점 유지
    return rank >= n_rm


def process_scene(path):
    """[cache] 한 씬의 모든 frame: out[pipeline][method] = (n_frames, F, 3) (AP_top50, AP_top1, n_cand)"""
    df = pd.read_csv(path, usecols=COLS)
    out = {p: {m: [] for m in METHODS} for p in cfgs.pipelines}
    sid = int(df['scene_id'].iloc[0])
    for aid, d in df.groupby('ann_id', sort=True):
        fr = {'pred_score': d['pred_score'].to_numpy(np.float64), 'total': d['total'].to_numpy(np.float64),
              'inst': d['source_instance_index'].to_numpy(), 'valid': np.ones(len(d), bool),   # 캐시는 이미 collision 제외
              'normal': d[['normal_x', 'normal_y', 'normal_z']].to_numpy(np.float64),
              'point': d[['point_x', 'point_y', 'point_z']].to_numpy(np.float64),
              'gt_obj': d['gt_object_index'].to_numpy(), 'gt': d['gt_score'].to_numpy(np.float64)}
        ranks, n_valid = filter_ranks(fr, np.random.default_rng(sid * 1000 + int(aid)), with_oracle=True)
        for m, rk in ranks.items():
            res = {p: [] for p in cfgs.pipelines}
            for x in FRACS:
                keep = keep_mask(rk, n_valid, x)
                for p in cfgs.pipelines:
                    ids, n_after_nms = build_list(fr, keep, p)
                    res[p].append(list_metrics(fr['gt'][ids], fr['pred_score'][ids], n_after_nms))
            for p in cfgs.pipelines:
                out[p][m].append(np.array(res[p]))
    return sid, {p: {m: np.stack(v) for m, v in mv.items()} for p, mv in out.items()}


class FastSuctionScorer:
    """suctionnetAPI get_suction_score 와 같은 값을 빠르게 계산.
    get_smoothness_score 는 흡착 축에서 거리 < 0.011 m 인 dense 모델 점만 사용하므로
    (축 주변 원통) 그 원통을 완전히 덮는 점들만 KD-tree 로 뽑아서 공식 함수에 넣는다 -> 결과 동일.
    wrench 의 center 는 공식과 같이 dense 모델 전체 평균 (물체/frame 당 1번 계산)."""
    CYL_R = 0.011            # get_smoothness_score: radius + 0.001
    STEP = 0.01              # 축 방향 샘플 간격

    def __init__(self, dense_models):
        from scipy.spatial import cKDTree
        self.dense = dense_models
        self.trees = [cKDTree(m) for m in dense_models]
        self.lo = [m.min(0) - self.CYL_R for m in dense_models]
        self.hi = [m.max(0) + self.CYL_R for m in dense_models]
        self.ball_r = np.sqrt(self.CYL_R ** 2 + (self.STEP / 2) ** 2) + 1e-4
        self.frame_key, self.centers = None, {}

    def set_frame(self, key, poses, align, camera_pose):
        from suctionnetAPI.utils.eval_utils import transform_points
        self.frame_key, self.poses, self.centers = key, poses, {}
        g = transform_points(np.array([[0, 0, -1]], dtype=np.float32), np.linalg.inv(np.matmul(align, camera_pose)))
        self.g_direction = g / np.linalg.norm(g)

    def _center(self, oi):
        from suctionnetAPI.utils.eval_utils import transform_points
        if oi not in self.centers:
            self.centers[oi] = transform_points(self.dense[oi], self.poses[oi]).mean(axis=0)
        return self.centers[oi]

    def score(self, suction, oi):
        from suctionnetAPI.utils.eval_utils import transform_points, get_smoothness_score, get_wrench_score
        point, direction = suction[4:7], suction[1:4]
        pose = self.poses[oi]
        R, t = pose[:3, :3], pose[:3, 3]
        c = R.T @ (point - t)                                    # 모델 좌표계의 축
        dv = R.T @ (direction / np.linalg.norm(direction))
        with np.errstate(divide='ignore', invalid='ignore'):     # slab: 축이 (bbox + 반지름) 안에 있는 구간
            t1, t2 = (self.lo[oi] - c) / dv, (self.hi[oi] - c) / dv
        tmin = np.nanmax(np.where(dv != 0, np.minimum(t1, t2), -np.inf))
        tmax = np.nanmin(np.where(dv != 0, np.maximum(t1, t2), np.inf))
        inside_par = np.all((dv != 0) | ((c >= self.lo[oi]) & (c <= self.hi[oi])))
        if not inside_par or tmin > tmax:
            idx = np.zeros(0, np.int64)
        else:
            ts = np.arange(tmin, tmax + self.STEP, self.STEP)
            hits = self.trees[oi].query_ball_point(c[None, :] + ts[:, None] * dv[None, :], self.ball_r)
            idx = np.unique(np.concatenate([np.asarray(h, np.int64) for h in hits])) if len(hits) else np.zeros(0, np.int64)
        pts = transform_points(self.dense[oi][idx], pose) if len(idx) else np.zeros((0, 3))
        smooth = get_smoothness_score(point, direction, pts)
        wrench = get_wrench_score(point, direction, self._center(oi), self.g_direction)
        return smooth, wrench


def process_scene_npz(args):
    """[npz] 수집 결과로 frame 별 필터링 설정 전부 평가. GT 는 평가 목록에 들어간 점만 공식 함수로 계산"""
    path, camera, out_path = args
    if cfgs.resume and os.path.exists(out_path):
        z = np.load(out_path, allow_pickle=True)
        return int(z['sid']), z['out'].item()
    from threadpoolctl import threadpool_limits
    from scipy.spatial import cKDTree
    from suctionnetAPI import SuctionNetEval
    from suctionnetAPI.utils.eval_utils import (create_table_points, transform_points, voxel_sample_points,
                                                collision_detection, get_suction_score)
    d = np.load(path)
    need = {'coord', 'normal', 'obj_id', 'anno_idx', 'coll_logit'}
    if not need <= set(d.files):
        raise KeyError(f'{path}: {sorted(need - set(d.files))} 없음 -> seungjun_collect_score_range.py --num_pt 1024 로 다시 수집')
    sid = int(Path(path).stem.split('_')[-1])
    evaluator = SuctionNetEval(root=cfgs.dataset_root, camera=camera)
    models, dense_models, _ = evaluator.get_scene_models(sid, ann_id=0)             # eval_scene 과 동일
    models = [voxel_sample_points(m, 0.005) for m in models]
    scorer = FastSuctionScorer(dense_models)
    table = create_table_points(1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=0.01)
    score = d['score'].astype(np.float64)
    total = (d['aleatoric'].astype(np.float64) + d['epistemic'].astype(np.float64)) / 100.0
    valid_all = d['coll_logit'].astype(np.float32) <= cfgs.coll_thresh
    coord, normal = d['coord'].astype(np.float64), d['normal'].astype(np.float64)
    obj_id = d['obj_id']
    gt_filter = d['gt_seal'].astype(np.float64) * d['gt_wrench'].astype(np.float64)
    if 'gt_coll' in d.files:
        gt_filter = np.where(d['gt_coll'].astype(bool) & np.isfinite(gt_filter), 0.0, gt_filter)
    view = d['anno_idx'][obj_id]
    out = {p: {m: [] for m in METHODS} for p in cfgs.pipelines}
    n_gt = []
    with threadpool_limits(limits=1):
        for aid in np.unique(view):
            m = view == aid
            _, poses, camera_pose, align = evaluator.get_model_poses(sid, int(aid))
            trans = [transform_points(mm, pp) for mm, pp in zip(models, poses)]
            scorer.set_frame(int(aid), poses, align, camera_pose)
            scene = np.concatenate(trans)
            seg = np.concatenate([np.full(len(t), i) for i, t in enumerate(trans)])
            coll_scene = np.concatenate([scene, transform_points(table, np.linalg.inv(align @ camera_pose))])
            fr = {'pred_score': score[m], 'total': total[m], 'inst': obj_id[m], 'valid': valid_all[m],
                  'normal': normal[m], 'point': coord[m], 'gt': gt_filter[m]}
            fr['gt_obj'] = seg[cKDTree(scene).query(fr['point'], k=1)[1]]                # eval: 가장 가까운 모델 점의 물체
            ranks, n_valid = filter_ranks(fr, np.random.default_rng(sid * 1000 + int(aid)), with_oracle=True)
            lists = {}
            for mt, rk in ranks.items():
                for fi, x in enumerate(FRACS):
                    keep = keep_mask(rk, n_valid, x)
                    for p in cfgs.pipelines:
                        lists[(p, mt, fi)] = build_list(fr, keep, p)
            # 평가 목록에 들어간 점만 GT 계산 (eval_suction 과 같은 함수 / 인자)
            U = np.unique(np.concatenate([ids for ids, _ in lists.values()]))
            gt = np.full(len(fr['pred_score']), np.nan)
            for oi in np.unique(fr['gt_obj'][U]):
                ids = U[fr['gt_obj'][U] == oi]
                rows = np.column_stack((fr['pred_score'][ids], fr['normal'][ids], fr['point'][ids]))
                coll = collision_detection([rows], [trans[oi]], coll_scene, outlier=0.05)[0]
                for j, pid in enumerate(ids):
                    if coll[j]:
                        gt[pid] = 0.0
                    else:
                        sm, wr = scorer.score(rows[j], oi)
                        gt[pid] = sm * wr
            n_gt.append((len(U), len(fr['pred_score'])))
            for p in cfgs.pipelines:
                for mt in ranks:
                    values = []
                    for fi in range(len(FRACS)):
                        ids, n_after_nms = lists[(p, mt, fi)]
                        values.append(list_metrics(gt[ids], fr['pred_score'][ids], n_after_nms))
                    out[p][mt].append(np.array(values))
    out = {p: {mt: np.stack(v) for mt, v in mv.items()} for p, mv in out.items()}
    out['_n_gt'] = np.array(n_gt)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, sid=sid, out=np.array(out, dtype=object))
    return sid, out


# ---------------------------------------------------------------- run
_trapz = getattr(np, 'trapezoid', None) or np.trapz
results, ap_rows, sp_rows = {}, [], []


def summarize_per_scene(lab, per_scene):
    """Aggregate scene outputs by frame; MAE uses finite-candidate counts."""
    scenes = sorted(per_scene)
    R = {'scenes': scenes, 'pipelines': {}}
    for p in cfgs.pipelines:
        # columns: AP_top50, AP_top1, n_eval, sum_abs_error, n_after_nms, n_finite_for_mae
        A = {m: np.concatenate([per_scene[s][p][m] for s in scenes]) for m in METHODS}
        C = {m: A[m].mean(0) for m in METHODS}
        post = {}
        for m in METHODS:
            n_eval = A[m][:, :, 2].sum(0)
            n_nms = A[m][:, :, 4].sum(0)
            n_mae = A[m][:, :, 5].sum(0)
            post[m] = {
                'mae': A[m][:, :, 3].sum(0) / np.maximum(n_mae, 1),
                'nms_coverage': n_nms / max(n_nms[0], 1),
                'eval_coverage': n_eval / max(n_eval[0], 1),
            }
        rand = np.stack([C[f'random{r}'] for r in range(cfgs.n_random)])
        C['random'], C['random_min'], C['random_max'] = rand.mean(0), rand.min(0), rand.max(0)
        for key in ('mae', 'nms_coverage', 'eval_coverage'):
            values = np.stack([post[f'random{r}'][key] for r in range(cfgs.n_random)])
            post['random'] = post.get('random', {})
            post['random'][key] = values.mean(0)
            post['random'][key + '_min'] = values.min(0)
            post['random'][key + '_max'] = values.max(0)
        aurg = {mt: float(_trapz(C['uncertainty'][:, j] - C['random'][:, j], FRACS)) for j, mt in enumerate(METRICS)}
        mae_aurc = {m: float(_trapz(post[m]['mae'], FRACS)) for m in SHOW_METHODS}
        mae_aurg = float(_trapz(post['random']['mae'] - post['uncertainty']['mae'], FRACS))
        R['pipelines'][p] = {'curves': C, 'post': post, 'aurg': aurg,
                             'mae_aurc': mae_aurc, 'mae_aurg': mae_aurg,
                             'n_frames': len(A['uncertainty'])}
        for s in scenes:
            v = per_scene[s][p]['uncertainty'][:, 0]                                      # x=0 (필터링 없음)
            ap_rows.append({'split': lab, 'pipeline': p, 'scene': s, 'frames': len(v),
                            'AP_top50': v[:, 0].mean(), 'AP_top1': v[:, 1].mean(), 'cand_per_frame': v[:, 2].mean()})
        for m in SHOW_METHODS:
            for fi, x in enumerate(FRACS):
                sp_rows.append({'split': lab, 'pipeline': p, 'method': m, 'frac_filtered': x,
                                'AP_top50': C[m][fi, 0], 'AP_top1': C[m][fi, 1],
                                'eval_cand_per_frame': C[m][fi, 2],
                                'nms_cand_per_frame': C[m][fi, 4],
                                'post_nms_mae': post[m]['mae'][fi],
                                'post_nms_coverage': post[m]['nms_coverage'][fi],
                                'eval_list_coverage': post[m]['eval_coverage'][fi]})
    return R


per_label_scenes = {}
for lab, cdir in zip(labels, IN_DIRS):
    if MODE == 'cache':
        files = sorted(glob.glob(os.path.join(cdir, 'scene_*', 'samples.csv.gz')))
        func, jobs = process_scene, files
    else:
        files = sorted(glob.glob(os.path.join(cdir, 'scene_*.npz')))
        camera = cfgs.camera or ('kinect' if 'kinect' in Path(cdir).name else 'realsense')
        func = process_scene_npz
        jobs = [(f, camera, os.path.join(cfgs.out_dir, 'per_scene', lab, Path(f).name)) for f in files]
    if not files:
        raise FileNotFoundError(f'no scene files in {cdir}')
    per_scene = {}
    with Pool(min(cfgs.workers, len(files))) as pool:
        for sid, out in tqdm(pool.imap_unordered(func, jobs), total=len(jobs), desc=f'{lab} (scenes)'):
            per_scene[sid] = out
    if MODE == 'npz':
        ng = np.concatenate([per_scene[s_]['_n_gt'] for s_ in per_scene])
        print(f'[{lab}] GT 계산한 점: frame 당 평균 {ng[:, 0].mean():.0f} / 샘플 점 {ng[:, 1].mean():.0f} ({ng[:, 0].sum() / ng[:, 1].sum() * 100:.1f}%)')
    per_label_scenes[lab] = per_scene
    results[lab] = summarize_per_scene(lab, per_scene)

if cfgs.pool_all:
    if cfgs.aggregate_label in results:
        raise ValueError(f'aggregate_label duplicates an input label: {cfgs.aggregate_label}')
    pooled = {}
    for lab, per_scene in per_label_scenes.items():
        overlap = set(pooled) & set(per_scene)
        if overlap:
            raise ValueError(f'cannot pool duplicate scene ids from {lab}: {sorted(overlap)}')
        pooled.update(per_scene)
    results[cfgs.aggregate_label] = summarize_per_scene(cfgs.aggregate_label, pooled)

pd.DataFrame(ap_rows).to_csv(os.path.join(cfgs.out_dir, 'reproduced_ap.csv'), index=False, float_format='%.6g')
pd.DataFrame(sp_rows).to_csv(os.path.join(cfgs.out_dir, 'eval_sparsification.csv'), index=False, float_format='%.6g')

# ---------------------------------------------------------------- text
L = [f'필터링: 물체(예측 instance)별로 점 x% 제거 -> 물체별 top-{cfgs.save_topk} -> NMS({cfgs.nms_distance:.2f} m, '
     f'{cfgs.nms_angle_deg:.0f} deg) -> GT 물체별 top-{cfgs.eval_obj_topk} -> 공식 AP',
     ('GT = 평가 코드 smoothness*wrench, 충돌이면 0 (analyze_nms_error_uncertainty 캐시), AP 는 % 단위' if MODE == 'cache' else
      'GT = suctionnetAPI 공식 함수로 평가 목록 점만 계산 (smoothness*wrench, 충돌이면 0), predicted collision 은 inference 와 동일 처리, AP 는 % 단위'), '']
for lab, R in results.items():
    nf = R['pipelines'][cfgs.pipelines[0]]['n_frames']
    L.append(f"################ {lab}  (scenes {R['scenes'][0]}~{R['scenes'][-1]}, {len(R['scenes'])} scenes, {nf:,} frames)")
    hdr = f"  {'pipeline / method':<44} " + ' '.join(f"{int(round(x * 100)):>3d}%" + ' ' * 9 for x in FRACS)
    for j, mt in enumerate(METRICS):
        L.append(f"[{mt}]  x = 물체별 필터링 비율   (값: AP%  /  평가 후보 수)")
        L.append(hdr)
        for p, pr in R['pipelines'].items():
            C = pr['curves']
            for m in SHOW_METHODS:
                cells = ' '.join(f"{C[m][fi, j] * 100:6.2f}/{C[m][fi, 2]:4.1f} " for fi in range(len(FRACS)))
                L.append(f"  {PIPE_NAMES[p] + ' / ' + m:<44} {cells}")
            L.append(f"  {'':<44} AURG(uncertainty - random) = {pr['aurg'][mt] * 100:+.3f} (AP% · 비율)")
    L.append('[Post-NMS MAE / actual coverage]  값: MAE / NMS coverage')
    L.append(hdr)
    for p, pr in R['pipelines'].items():
        for m in SHOW_METHODS:
            post = pr['post'][m]
            cells = ' '.join(f"{post['mae'][fi]:6.3f}/{post['nms_coverage'][fi]:4.2f} " for fi in range(len(FRACS)))
            L.append(f"  {PIPE_NAMES[p] + ' / ' + m:<44} {cells}")
        L.append(f"  {'':<44} AURC unc/random = {pr['mae_aurc']['uncertainty']:.5f}/"
                 f"{pr['mae_aurc']['random']:.5f}, AURG(random-unc) = {pr['mae_aurg']:+.5f}")
    L.append('')
text = '\n'.join(L)
print(text)
with open(os.path.join(cfgs.out_dir, 'summary_eval_sparsification.txt'), 'w') as fp:
    fp.write(text + '\n')
with open(os.path.join(cfgs.out_dir, 'summary_eval_sparsification.json'), 'w') as fp:
    json.dump({lab: {'scenes': R['scenes'], 'fracs': FRACS.tolist(),
                     'pipelines': {p: {'aurg': pr['aurg'], 'n_frames': pr['n_frames'],
                                       'mae_aurc': pr['mae_aurc'], 'mae_aurg': pr['mae_aurg'],
                                       'curves': {m: pr['curves'][m].tolist() for m in SHOW_METHODS + ['random_min', 'random_max']},
                                       'post_nms': {m: {k: v.tolist() for k, v in pr['post'][m].items()}
                                                    for m in SHOW_METHODS}}
                                   for p, pr in R['pipelines'].items()}}
               for lab, R in results.items()}, fp, indent=2)

# ---------------------------------------------------------------- figures
x = FRACS * 100
YLAB = {'AP_top50': 'AP_top50 (%)', 'AP_top1': 'AP_top1 (%)'}


def plot_e1(lab, R, with_oracle, suffix):
    """with_oracle=False (v2): oracle 선 없이 y 축을 데이터 범위로 확대 (npz 입력은 oracle 이 없어 항상 생략)"""
    pipes = list(R['pipelines'])
    ref = R['pipelines'].get('corrected')
    fig, axes = plt.subplots(len(pipes), len(METRICS), figsize=(5.4 * len(METRICS), 4.4 * len(pipes)), squeeze=False)
    for i, p in enumerate(pipes):
        C, pr = R['pipelines'][p]['curves'], R['pipelines'][p]
        for j, mt in enumerate(METRICS):
            ax = axes[i][j]
            ys = [C['random_min'][:, j], C['random_max'][:, j], C['uncertainty'][:, j]]
            ax.fill_between(x, C['random_min'][:, j] * 100, C['random_max'][:, j] * 100, color=INK_3, alpha=0.2, lw=0)
            ax.plot(x, C['random'][:, j] * 100, color=INK_3, lw=1.8, marker='o', ms=3,
                    label=f'random filtering ({cfgs.n_random} seeds)')
            if with_oracle and 'oracle' in C:
                ax.plot(x, C['oracle'][:, j] * 100, color=INK, lw=1.6, ls='--',
                        label='oracle (filter highest pre-NMS GT error)')
            ax.plot(x, C['uncertainty'][:, j] * 100, color=C_UNC, lw=2.2, marker='o', ms=4,
                    label='filter highest raw uncertainty first')
            if p == 'base' and ref is not None:                                   # 비교: 필터링 없는 corrected
                yref = ref['curves']['uncertainty'][0, j]
                ax.axhline(yref * 100, color=INK_2, lw=1.2, ls=':', label='corrected, no filtering')
                ys.append(np.array([yref]))
            ax.set_title(f"{PIPE_NAMES[p]} — {mt}\nAURG {pr['aurg'][mt] * 100:+.3f}  |  no filter: {C['uncertainty'][0, j] * 100:.2f}",
                         fontsize=10)
            ax.set_xlabel('% of points filtered per object before top-200')
            ax.set_ylabel(YLAB[mt] + '  ↑')
            if not with_oracle:
                v = np.concatenate(ys) * 100
                pad = max(0.1 * (v.max() - v.min()), 0.2)
                ax.set_ylim(max(0, v.min() - pad), v.max() + pad)
            else:
                ax.set_ylim(bottom=0)
            ax.legend(loc='lower left', fontsize=8)
    fig.suptitle(f'Uncertainty filtering at inference — {lab}' + ('' if with_oracle else '  (without oracle, y-axis zoomed)') + '\n'
                 f'(filter x% per object → top-{cfgs.save_topk}/object → NMS → top-{cfgs.eval_obj_topk}/GT object → official AP)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(cfgs.out_dir, f'fig_e1_eval_sparsification_{lab}{suffix}.png'), dpi=150)
    plt.close(fig)


for lab, R in results.items():
    plot_e1(lab, R, with_oracle=True, suffix='')
    plot_e1(lab, R, with_oracle=False, suffix='_v2')

# fig_e2: random 대비 이득
PIPE_LS = {'base': '-', 'corrected': '--'}
fig, axes = plt.subplots(1, len(METRICS), figsize=(5.4 * len(METRICS), 4.4), squeeze=False)
for j, mt in enumerate(METRICS):
    ax = axes[0][j]
    for si, (lab, R) in enumerate(results.items()):
        for p, pr in R['pipelines'].items():
            C = pr['curves']
            ax.plot(x, (C['uncertainty'][:, j] - C['random'][:, j]) * 100, color=SPLIT_COLORS[si % 3], ls=PIPE_LS[p],
                    lw=2, marker='o', ms=3, label=f'{lab} — {p}')
    ax.axhline(0, color=INK_3, lw=1.5)
    ax.set_title(f'{mt}: uncertainty filtering − random filtering')
    ax.set_xlabel('% of points filtered per object before top-200')
    ax.set_ylabel('Δ AP (%p)  (>0 = better than random)')
    ax.legend(loc='upper left', fontsize=8)
fig.suptitle('Gain of uncertainty filtering over random filtering (official AP)', x=0.01, ha='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(cfgs.out_dir, 'fig_e2_gain_over_random.png'), dpi=150)
plt.close(fig)

# fig_e3: post-NMS MAE and actual coverage
for lab, R in results.items():
    pipes = list(R['pipelines'])
    fig, axes = plt.subplots(len(pipes), 2, figsize=(11, 4.4 * len(pipes)), squeeze=False)
    for i, p in enumerate(pipes):
        pr = R['pipelines'][p]
        unc, rnd = pr['post']['uncertainty'], pr['post']['random']
        ax = axes[i, 0]
        ax.fill_between(x, rnd['mae_min'], rnd['mae_max'], color=INK_3, alpha=0.2, lw=0)
        ax.plot(x, rnd['mae'], color=INK_3, lw=1.8, marker='o', ms=3,
                label=f'Random (AURC={pr["mae_aurc"]["random"]:.4f})')
        ax.plot(x, unc['mae'], color=C_UNC, lw=2.2, marker='o', ms=4,
                label=f'Total uncertainty (AURC={pr["mae_aurc"]["uncertainty"]:.4f})')
        ax.set_title(f'{PIPE_NAMES[p]} — MAE of final eval candidates')
        ax.set_xlabel('% filtered per object before top-200')
        ax.set_ylabel('Post-NMS MAE  ↓')
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        ax = axes[i, 1]
        ax.plot(x, rnd['nms_coverage'], color=INK_3, lw=1.8, marker='o', ms=3, label='Random — after NMS')
        ax.plot(x, unc['nms_coverage'], color=C_UNC, lw=2.2, marker='o', ms=4, label='Uncertainty — after NMS')
        ax.plot(x, rnd['eval_coverage'], color=INK_3, lw=1.3, ls='--', label='Random — final eval list')
        ax.plot(x, unc['eval_coverage'], color=C_UNC, lw=1.6, ls='--', label='Uncertainty — final eval list')
        ax.axhline(1.0, color=INK, lw=1, ls=':')
        ax.set_title(f'{PIPE_NAMES[p]} — actual downstream coverage')
        ax.set_xlabel('% filtered per object before top-200')
        ax.set_ylabel('Candidate count / count at 0%')
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    fig.suptitle(f'Post-NMS uncertainty filtering — {lab}', x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(cfgs.out_dir, f'fig_e3_post_nms_mae_coverage_{lab}.png'), dpi=180)
    plt.close(fig)

print(f'\nsaved to {cfgs.out_dir}')
