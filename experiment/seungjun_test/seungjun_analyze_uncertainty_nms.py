"""
inference 방식(물체별 top-200 -> NMS)으로 고른 후보에 대한 Sparsification curve.
(seungjun_collect_score_range.py 로 저장한 결과 사용. GT 와 coord/normal 이 저장되어 있어야 함)

후보 선택 (inference_mpt.py + 평가 코드 eval_suction 재현)
  top200     : 물체별로 score * (coll_logit <= 0.5) 기준 상위 200개 (저장되는 score 는 원래 score)
  top200_nms : annotation(시점) 별로 모든 물체의 top200 을 합친 뒤 SuctionGroup.nms(0.02 m, 181 deg)
               -> eval_suction 과 같은 NMS. 시점 사이 / 씬 사이에는 NMS 적용 안 함
  all        : (참고) 선택 없이 모든 점. --selections 에 all 을 넣으면 같이 계산 (max_points 로 서브샘플)

Sparsification (split 안의 모든 시점 후보를 모아서 계산)
  - total uncertainty (aleatoric + epistemic, /100) 가 큰 후보부터 제거 -> 남은 후보의 RMSE(pred vs GT)
  - random 제거 (n_random seed 평균, min~max 밴드), oracle 제거 (실제 오차 큰 것부터)
  - AUSE = uncertainty - oracle 면적 (작을수록 좋음), AURG = random - uncertainty 면적 (>0 이면 random 보다 나음)
  - GT 가 없는 후보(GT 상 배경)는 NMS 에는 참여하고, RMSE 계산에서만 제외
  - all / GT=0 / GT>0 따로 보고
  - GT = seal * wrench (학습 target). --gt_zero_on_collision 을 주면 GT collision 인 점은 GT = 0 (평가 코드 방식)
    (GT collision 은 suction/*.npz 의 collision 라벨. 배경이라 GT 가 NaN 인 점은 그대로 제외)

출력 (기본: experiment/seungjun_test/uncertainty_analysis/nms/, --gt_zero_on_collision 이면 nms_gtcoll0/)
  summary_uncertainty_nms.txt / .json, sparsification_nms.csv
  fig_n1_sparsification_<label>.png : split 별 (행 = 선택 방식, 열 = all / GT=0 / GT>0)
  fig_n2_sparsification_compare.png : split / 선택 방식 비교 (RMSE 를 제거 전 값으로 정규화)

사용 예:
  python experiment/seungjun_test/seungjun_analyze_uncertainty_nms.py \\
      --data_dirs experiment/seungjun_test/score_range/test_seen_realsense_numpt1024 \\
                  experiment/seungjun_test/score_range/test_novel_realsense_numpt1024 \\
      --labels seen novel
"""
import os
import json
import glob
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm
from suctionnetAPI.suction import SuctionGroup

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument('--data_dirs', nargs='+', required=True, help='split 별 scene_XXXX.npz 폴더')
parser.add_argument('--labels', nargs='*', default=None, help='split 이름 (기본: 폴더 이름)')
parser.add_argument('--out_dir', default=None, help='기본: uncertainty_analysis/nms (옵션에 따라 _gtcoll0)')
parser.add_argument('--gt_zero_on_collision', action='store_true',
                    help='GT collision(label collision) 인 점의 GT 를 0 으로 (평가 코드처럼). 기본: 학습 target 그대로 (seal*wrench)')
parser.add_argument('--selections', nargs='+', default=['top200', 'top200_nms'], choices=['all', 'top200', 'top200_nms'])
parser.add_argument('--topk', type=int, default=200)
parser.add_argument('--coll_thresh', type=float, default=0.5, help='inference_mpt.py 와 같이 coll_logit <= thresh (logit 기준)')
parser.add_argument('--nms_distance', type=float, default=0.02, help='eval_suction 과 동일 (m)')
parser.add_argument('--nms_angle_deg', type=float, default=181.0, help='eval_suction 과 동일 (181 = 각도 무시)')
parser.add_argument('--max_points', type=int, default=30_000_000, help="'all' 선택 시 split 당 최대 점 수")
parser.add_argument('--n_random', type=int, default=20, help='random 제거 곡선 seed 수')
cfgs = parser.parse_args()
labels = cfgs.labels or [Path(d.rstrip('/')).name for d in cfgs.data_dirs]
assert len(labels) == len(cfgs.data_dirs), '--labels 개수가 --data_dirs 와 다름'
if cfgs.out_dir is None:
    cfgs.out_dir = str(SEUNGJUN_TEST_DIR / 'uncertainty_analysis' / ('nms_gtcoll0' if cfgs.gt_zero_on_collision else 'nms'))
os.makedirs(cfgs.out_dir, exist_ok=True)

SEL_NAMES = {'all': 'all points', 'top200': f'top-{cfgs.topk} / object',
             'top200_nms': f'top-{cfgs.topk} / object + NMS'}

# ---------------------------------------------------------------- style
SPLIT_COLORS = ['#2a78d6', '#eb6834', '#1baf7a']
SEL_LS = {'top200_nms': '-', 'top200': '--', 'all': ':'}
INK, INK_2, INK_3, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
C_UNC = '#2a78d6'
plt.rcParams.update({
    'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb',
    'axes.edgecolor': INK_2, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.size': 10, 'axes.titlesize': 11, 'legend.frameon': False,
})


# ---------------------------------------------------------------- selection
def topk_mask(values, obj_id, k):
    """물체(obj_id)별로 values 가 큰 순서 top-k 인 점을 True (동률은 저장 순서)"""
    order = np.lexsort((-values, obj_id))
    obj_sorted = obj_id[order]
    rank = np.arange(len(order)) - np.searchsorted(obj_sorted, obj_sorted, side='left')
    mask = np.zeros(len(values), dtype=bool)
    mask[order[rank < k]] = True
    return mask


def nms_mask(cand_ids, score, normal, coord):
    """cand_ids 후보에 eval_suction 과 같은 NMS 적용 -> 살아남은 후보 id"""
    if len(cand_ids) == 0:
        return cand_ids
    rows = np.column_stack((score[cand_ids], normal[cand_ids], coord[cand_ids], cand_ids)).astype(np.float64)
    kept = SuctionGroup(rows).nms(cfgs.nms_distance, np.deg2rad(cfgs.nms_angle_deg)).suction_group_array
    return kept[:, 7].astype(np.int64)


def load_split(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, 'scene_*.npz')))
    if not files:
        raise FileNotFoundError(f'no scene_*.npz in {data_dir}')
    out = {sel: {'mu': [], 'var': [], 'gt': []} for sel in cfgs.selections}
    stats_ = {sel: {'n_cand': 0, 'n_nan': 0} for sel in cfgs.selections}
    n_views, n_total = 0, 0
    if 'all' in cfgs.selections:
        tot = sum(int(np.load(f)['obj_npts'].sum()) for f in files)
        keep_p = min(1.0, cfgs.max_points / max(1, tot))
    rng = np.random.default_rng(0)
    for f in tqdm(files, desc=Path(data_dir).name, leave=False):
        d = np.load(f)
        need = {'gt_seal', 'coord', 'normal', 'obj_id', 'anno_idx'}
        if not need <= set(d.files):
            raise KeyError(f'{f} 에 {sorted(need - set(d.files))} 가 없음 -> seungjun_collect_score_range.py 로 다시 저장 필요')
        s = d['score'].astype(np.float32)
        coll = d['coll_logit'].astype(np.float32)
        var = (d['aleatoric'].astype(np.float32) + d['epistemic'].astype(np.float32)) / 100.0
        gt = d['gt_seal'].astype(np.float32) * d['gt_wrench'].astype(np.float32)
        if cfgs.gt_zero_on_collision:                 # 충돌이면 GT = 0 (NaN 은 유지)
            gt = np.where(d['gt_coll'].astype(bool) & np.isfinite(gt), 0.0, gt).astype(np.float32)
        coord = d['coord'].astype(np.float32)
        normal = d['normal'].astype(np.float32)
        obj_id = d['obj_id']
        view = d['anno_idx'][obj_id]                  # 점별 annotation 번호
        n_total += len(s)
        ok = np.isfinite(gt) & np.isfinite(var) & (var > 0)

        sel_ids = {}
        top = topk_mask(s * (coll <= cfgs.coll_thresh), obj_id, cfgs.topk)
        if 'top200' in cfgs.selections:
            sel_ids['top200'] = np.flatnonzero(top)
        if 'top200_nms' in cfgs.selections:
            top_ids = np.flatnonzero(top)
            kept = [nms_mask(top_ids[view[top_ids] == a], s, normal, coord) for a in np.unique(view[top_ids])]
            sel_ids['top200_nms'] = np.concatenate(kept) if kept else np.zeros(0, np.int64)
        if 'all' in cfgs.selections:
            sel_ids['all'] = np.flatnonzero(rng.random(len(s)) < keep_p) if keep_p < 1 else np.arange(len(s))
        n_views += len(np.unique(view))

        for sel, ids in sel_ids.items():
            stats_[sel]['n_cand'] += len(ids)
            stats_[sel]['n_nan'] += int((~ok[ids]).sum())
            ids = ids[ok[ids]]
            out[sel]['mu'].append(s[ids]); out[sel]['var'].append(var[ids]); out[sel]['gt'].append(gt[ids])
    for sel in out:
        out[sel] = {k: np.concatenate(v) for k, v in out[sel].items()}
        stats_[sel]['cand_per_view'] = stats_[sel]['n_cand'] / max(1, n_views)
    return out, stats_, {'n_scenes': len(files), 'n_views': n_views, 'n_total': n_total}


# ---------------------------------------------------------------- sparsification
FRACS = np.linspace(0, 0.99, 100)
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def remaining_rmse(sq_err, order_keep_first):
    cs = np.cumsum(sq_err[order_keep_first], dtype=np.float64)
    n_keep = np.maximum(1, np.round(len(sq_err) * (1 - FRACS)).astype(np.int64))
    return np.sqrt(cs[n_keep - 1] / n_keep)


def sparsification(mu, var, gt, n_random, seed=0):
    rng = np.random.default_rng(seed)
    sq = (mu.astype(np.float64) - gt) ** 2
    tie = rng.random(len(sq))                        # float16 불확실성 동률을 랜덤하게 깨기
    curves = {'uncertainty': remaining_rmse(sq, np.lexsort((tie, var))),
              'oracle': remaining_rmse(sq, np.lexsort((tie, sq)))}
    rand = np.stack([remaining_rmse(sq, rng.permutation(len(sq))) for _ in range(n_random)])
    curves['random'] = rand.mean(0)
    curves['random_min'], curves['random_max'] = rand.min(0), rand.max(0)
    area = lambda y: float(_trapz(y, FRACS))
    base = curves['uncertainty'][0]
    m = {'n': int(len(sq)), 'rmse_full': float(base),
         'AUSE': area(curves['uncertainty'] - curves['oracle']),
         'AURG': area(curves['random'] - curves['uncertainty'])}
    m['AUSE_norm'] = m['AUSE'] / base if base > 0 else float('nan')
    m['AURG_norm'] = m['AURG'] / base if base > 0 else float('nan')
    for f in (0.1, 0.3, 0.5):
        i = int(round(f * 100))
        m[f'rmse@remove{int(f * 100)}%'] = {k: float(curves[k][i]) for k in ('uncertainty', 'random', 'oracle')}
    sub = rng.choice(len(sq), 2_000_000, replace=False) if len(sq) > 2_000_000 else slice(None)   # 순위 상관은 서브샘플
    m['spearman'] = float(stats.spearmanr(var[sub], np.abs(mu - gt)[sub]).correlation) if len(sq) > 2 else float('nan')
    return curves, m


# ---------------------------------------------------------------- run
SUBSETS = [('all', None), ('GT=0', 'zero'), ('GT>0', 'pos')]
results, rows = {}, []
for lab, ddir in zip(labels, cfgs.data_dirs):
    print(f'[{lab}] loading + top-{cfgs.topk} / NMS: {ddir}')
    data, sel_stats, info = load_split(ddir)
    results[lab] = {'info': info, 'sel_stats': sel_stats, 'sel': {}}
    for sel in cfgs.selections:
        mu, var, gt = data[sel]['mu'], data[sel]['var'], data[sel]['gt']
        results[lab]['sel'][sel] = {}
        for sname, key in SUBSETS:
            m = np.ones(len(mu), bool) if key is None else (gt == 0 if key == 'zero' else gt > 0)
            if m.sum() < 20:
                continue
            curves, met = sparsification(mu[m], var[m], gt[m], cfgs.n_random)
            results[lab]['sel'][sel][sname] = {'curves': curves, 'm': met}
            for k in ('uncertainty', 'random', 'oracle'):
                for f, y in zip(FRACS, curves[k]):
                    rows.append({'split': lab, 'selection': sel, 'subset': sname, 'method': k, 'frac_removed': f, 'rmse': y})
pd.DataFrame(rows).to_csv(os.path.join(cfgs.out_dir, 'sparsification_nms.csv'), index=False, float_format='%.6g')

# ---------------------------------------------------------------- text
L = [f'후보 선택: 물체별 top-{cfgs.topk} (score*(coll_logit<={cfgs.coll_thresh})) -> 시점별 NMS({cfgs.nms_distance} m, {cfgs.nms_angle_deg} deg)',
     '불확실성: aleatoric + epistemic (/100, score 단위 분산), RMSE: score 단위',
     'GT: ' + ('seal * wrench, GT collision 이면 0 (--gt_zero_on_collision)' if cfgs.gt_zero_on_collision else 'seal * wrench (학습 target, collision 미반영)'), '']
for lab in labels:
    info = results[lab]['info']
    L.append(f"################ {lab}  ({info['n_scenes']} scenes, {info['n_views']:,} views, {info['n_total']:,} pts)")
    for sel in cfgs.selections:
        st = results[lab]['sel_stats'][sel]
        L.append(f"[{SEL_NAMES[sel]}]  후보 {st['n_cand']:,} (시점당 {st['cand_per_view']:.1f}), GT 없음(제외) {st['n_nan']:,}")
        L.append(f"  {'subset':<6} {'N':>10} {'RMSE':>7} | {'AUSE':>7} {'AURG':>7} | {'AUSE/R0':>7} {'AURG/R0':>7} | "
                 f"{'rm30% unc':>9} {'random':>7} {'oracle':>7} | {'spearman':>8}")
        for sname, r in results[lab]['sel'][sel].items():
            m = r['m']; q = m['rmse@remove30%']
            L.append(f"  {sname:<6} {m['n']:>10,} {m['rmse_full']:>7.4f} | {m['AUSE']:>7.4f} {m['AURG']:>7.4f} | "
                     f"{m['AUSE_norm']:>7.3f} {m['AURG_norm']:>7.3f} | {q['uncertainty']:>9.4f} {q['random']:>7.4f} "
                     f"{q['oracle']:>7.4f} | {m['spearman']:>8.3f}")
    L.append('  AURG > 0 : 불확실성 기반 제거가 random 보다 RMSE 를 더 줄임 / AUSE 가 0 에 가까울수록 oracle 에 가까움')
    L.append('')
text = '\n'.join(L)
print(text)
with open(os.path.join(cfgs.out_dir, 'summary_uncertainty_nms.txt'), 'w') as fp:
    fp.write(text + '\n')
with open(os.path.join(cfgs.out_dir, 'summary_uncertainty_nms.json'), 'w') as fp:
    json.dump({lab: {'info': results[lab]['info'], 'selection_stats': results[lab]['sel_stats'],
                     'metrics': {sel: {s: r['m'] for s, r in v.items()} for sel, v in results[lab]['sel'].items()}}
               for lab in labels}, fp, indent=2)

# ---------------------------------------------------------------- figures
subset_names = [s for s, _ in SUBSETS]
x = FRACS * 100

# fig_n1: split 별, 행 = 선택 방식
for lab in labels:
    sels = [s for s in cfgs.selections if results[lab]['sel'].get(s)]
    fig, axes = plt.subplots(len(sels), len(subset_names), figsize=(5.2 * len(subset_names), 4.2 * len(sels)), squeeze=False)
    for i, sel in enumerate(sels):
        for j, sname in enumerate(subset_names):
            ax = axes[i][j]
            r = results[lab]['sel'][sel].get(sname)
            if r is None:
                ax.set_axis_off(); continue
            c, m = r['curves'], r['m']
            ax.fill_between(x, c['random_min'], c['random_max'], color=INK_3, alpha=0.2, lw=0)
            ax.plot(x, c['random'], color=INK_3, lw=1.8, label=f'random ({cfgs.n_random} seeds, min–max band)')
            ax.plot(x, c['oracle'], color=INK, lw=1.6, ls='--', label='oracle (true error)')
            ax.plot(x, c['uncertainty'], color=C_UNC, lw=2.2, label='total uncertainty')
            ax.set_title(f"{SEL_NAMES[sel]} — {sname}  (n={m['n']:,})\n"
                         f"AUSE={m['AUSE']:.4f}  AURG={m['AURG']:.4f}  ρ={m['spearman']:.3f}", fontsize=10)
            ax.set_xlabel('% of candidates removed (highest uncertainty first)')
            ax.set_ylabel('RMSE of remaining (score units)')
            ax.set_ylim(bottom=0)
    axes[0][0].legend(loc='lower left', fontsize=8)
    fig.suptitle(f'Sparsification on inference candidates — {lab}' + ('  [GT = 0 on collision]' if cfgs.gt_zero_on_collision else ''), x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(cfgs.out_dir, f'fig_n1_sparsification_{lab}.png'), dpi=150)
    plt.close(fig)

# fig_n2: 비교 (정규화). 색 = split, 선 스타일 = 선택 방식
fig, axes = plt.subplots(1, len(subset_names), figsize=(5.2 * len(subset_names), 4.6), squeeze=False)
for ax, sname in zip(axes[0], subset_names):
    for i, lab in enumerate(labels):
        for sel in cfgs.selections:
            r = results[lab]['sel'].get(sel, {}).get(sname)
            if r is None:
                continue
            c = r['curves']; base = c['uncertainty'][0]
            ax.plot(x, c['uncertainty'] / base, color=SPLIT_COLORS[i % 3], ls=SEL_LS[sel], lw=2,
                    label=f'{lab} — {SEL_NAMES[sel]}')
    ax.axhline(1.0, color=INK_3, lw=1.5, label='random (expected)')
    ax.set_title(sname)
    ax.set_xlabel('% of candidates removed (highest uncertainty first)')
    ax.set_ylabel('RMSE / RMSE at 0% removed')
    ax.set_ylim(bottom=0)
axes[0][0].legend(loc='lower left', fontsize=8)
fig.suptitle('Sparsification on inference candidates — comparison (normalized; below 1 = better than random)'
             + ('  [GT = 0 on collision]' if cfgs.gt_zero_on_collision else ''),
             x=0.01, ha='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(cfgs.out_dir, 'fig_n2_sparsification_compare.png'), dpi=150)
plt.close(fig)

print(f'\nsaved to {cfgs.out_dir}')
