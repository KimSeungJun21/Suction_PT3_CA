"""
inference 결과를 분석하는 스크립트.
입력 (scene_XXXX.npz, 형식 동일):
  - 기본: 이미 추론해 둔 all-points raw 를 seungjun_collect_risk_from_raw.py 로 변환한 데이터
          experiment/seungjun_test/risk_data/allpoints_ablation/<split>_<camera>_allpoints/   (씬당 32장)
  - 1024 샘플링: experiment/seungjun_test/risk_data/new_weight/<split>_<camera>_numpt1024/   (--data_dirs 로 지정)
  - (예전) seungjun_collect_score_range.py 로 저장한 결과도 그대로 사용 가능
예측 점수(score = gamma/10)가 [0, 1] 범위 안에 있는 비율과 범위 밖(<0, >1) 비율을 수치/그림으로 정리한다.

출력 (기본: seungjun_test/result/score_range/<split>_<camera>_allpoints/)
  summary.txt / summary.json      : 그룹별 비율(%) 표, 기본 통계, 가우시안 fit 결과
  per_scene.csv                   : 씬별 비율
  tolerance.csv                   : 허용오차(eps)별 범위 밖 비율  (s < -eps  or  s > 1+eps)
  fig1_histogram_gaussian.png     : 히스토그램 + 가우시안 fit + KDE (선형 / 로그 y축)
  fig2_ecdf.png                   : 누적분포(ECDF). x=0, x=1 에서의 값이 곧 범위 밖 비율
  fig3_outside_magnitude.png      : 범위 밖으로 "얼마나" 벗어났는지 + 허용오차별 비율 곡선
  fig4_per_scene.png              : 씬별 범위 밖 비율 막대 (strict / eps=1e-3)
  fig5_qq_normal.png              : 정규분포 Q-Q plot (가우시안 가정이 맞는지 확인)
  fig6_score_vs_uncertainty.png   : 점수 vs 불확실성 2D 히스토그램 + 영역별 불확실성 박스플롯
  fig7_pred_vs_gt.png             : 예측 vs 실제(GT) 2D 히스토그램 / GT 구간별 범위 밖 비율 / GT==0 점의 예측 분포
  gt_bins.csv                     : GT 구간별 예측 통계 (범위 밖 비율, 평균, MAE)
  (fig1, fig2 에도 GT 분포를 같이 그림)

GT(실제) score = gt_seal * gt_wrench  (학습 target / scale_parameter 와 같은 스케일, 0~1)
  -> 저장 파일에 gt_seal 이 없으면 GT 관련 출력은 건너뜀

그룹
  all          : 모든 pick point
  topk_col     : 물체별 top-k (score * (coll_logit <= 0.5) 기준) -> inference_mpt.py 에서 저장되는 방식
  topk_noncol  : 물체별 top-k (score 기준)                     -> inference_mpt_noncol.py 에서 저장되는 방식
                 (모든 포인트 모드로 수집했으면 물체의 전체 포인트 중 top-k)
  gt_free      : GT collision 없는 점
  gt_coll      : GT collision 있는 점

사용 예:
  python seungjun_test/seungjun_analyze_score_range.py --split test_seen                 # all points, seen
  python seungjun_test/seungjun_analyze_score_range.py --split all                       # seen + similar + novel
  python seungjun_test/seungjun_analyze_score_range.py --split test_seen --camera kinect # (먼저 collect_risk_from_raw --camera kinect)
  python seungjun_test/seungjun_analyze_score_range.py --data_dirs experiment/seungjun_test/risk_data/new_weight/test_seen_realsense_numpt1024 \
         --out_dir seungjun_test/result/score_range/test_seen_realsense_numpt1024      # 1024 샘플링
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
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SEUNGJUN_TEST_DIR.parent                                   # MPT_0402_2head_DWAloss
RISK_DATA_DIR = PROJECT_DIR / 'experiment' / 'seungjun_test' / 'risk_data'
SPLITS = ['test_seen', 'test_similar', 'test_novel']

parser = argparse.ArgumentParser()
parser.add_argument('--split', default='test_seen', help='test_seen | test_similar | test_novel | all (= 세 split 합침)')
parser.add_argument('--camera', default='realsense')
parser.add_argument('--risk_run', default='allpoints_ablation', help='risk_data/ 아래 변환 데이터 이름')
parser.add_argument('--data_dirs', nargs='*', default=None, help='직접 지정 (여러 개면 합쳐서 분석). 주면 --split/--risk_run 무시')
parser.add_argument('--out_dir', default=None, help='기본: seungjun_test/result/score_range/<split>_<camera>_allpoints')
parser.add_argument('--topk', type=int, default=200, help='inference_mpt.py 의 k 값')
parser.add_argument('--coll_thresh', type=float, default=0.5, help='inference_mpt.py 와 동일하게 coll_logit <= thresh 를 통과로 봄')
parser.add_argument('--bins', type=int, default=200)
parser.add_argument('--tols', type=float, nargs='*', default=[0, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1])
parser.add_argument('--max_plot_points', type=int, default=300_000, help='KDE / Q-Q / 2D hist 용 샘플 수')
cfgs = parser.parse_args()
if cfgs.data_dirs:
    data_dirs = cfgs.data_dirs
    run_tag = '+'.join(Path(d.rstrip('/')).name for d in data_dirs)
else:
    splits = SPLITS if cfgs.split == 'all' else [cfgs.split]
    data_dirs = [str(RISK_DATA_DIR / cfgs.risk_run / f'{sp}_{cfgs.camera}_allpoints') for sp in splits]
    run_tag = f'{cfgs.split}_{cfgs.camera}_allpoints'
cfgs.data_dir = ' + '.join(data_dirs)          # 요약 출력용
out_dir = cfgs.out_dir or str(SEUNGJUN_TEST_DIR / 'result' / 'score_range' / run_tag)
os.makedirs(out_dir, exist_ok=True)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- style
C_BELOW = '#eb6834'   # < 0
C_IN = '#2a78d6'      # [0, 1]
C_ABOVE = '#1baf7a'   # > 1
INK = '#0b0b0b'
INK_2 = '#52514e'
INK_3 = '#8a8984'
GRID = '#e4e3df'
plt.rcParams.update({
    'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb',
    'axes.edgecolor': INK_2, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.size': 10, 'axes.titlesize': 11, 'legend.frameon': False,
})


# ---------------------------------------------------------------- load
files = sorted(f for d in data_dirs for f in glob.glob(os.path.join(d, 'scene_*.npz')) if not f.endswith('.tmp.npz'))
if not files:
    raise FileNotFoundError(f"no scene_*.npz in {cfgs.data_dir} (먼저 seungjun_collect_risk_from_raw.py 실행)")

groups = {k: [] for k in ['all', 'topk_col', 'topk_noncol', 'gt_free', 'gt_coll']}
gt_groups = {k: [] for k in groups}                        # 같은 점들의 GT score (NaN = GT 없음)
has_gt = all('gt_seal' in np.load(f).files for f in files)
if not has_gt:
    print("⚠️ 일부 파일에 GT(gt_seal/gt_wrench) 가 없음 -> GT 분석 생략 (collect 스크립트로 다시 저장하면 추가됨)")
unc_all = []
per_scene_rows = []


def topk_mask(values, obj_id, k):
    """물체(obj_id)별로 values 가 큰 순서 top-k 인 점을 True 로 표시 (물체마다 포인트 수가 달라도 동작)"""
    order = np.lexsort((-values, obj_id))
    obj_sorted = obj_id[order]
    rank = np.arange(len(order)) - np.searchsorted(obj_sorted, obj_sorted, side='left')
    mask = np.zeros(len(values), dtype=bool)
    mask[order[rank < k]] = True
    return mask


def load_scene(d):
    """새 형식(1차원 + obj_id) / 옛 형식((N_obj, 1024)) 모두 1차원으로 통일"""
    s = d['score']
    if s.ndim == 2:
        obj_id = np.repeat(np.arange(s.shape[0]), s.shape[1])
    else:
        obj_id = d['obj_id']
    flat = lambda k: d[k].reshape(-1)
    return s.reshape(-1), obj_id, flat


def region_counts(s):
    below = int((s < 0).sum())
    above = int((s > 1).sum())
    return below, s.size - below - above, above


n_pts_per_obj = []
for f in files:
    d = np.load(f)
    s, obj_id, flat = load_scene(d)
    s = s.astype(np.float32)
    coll = flat('coll_logit').astype(np.float32)
    gt = flat('gt_coll').astype(bool)
    unc = flat('aleatoric').astype(np.float32) + flat('epistemic').astype(np.float32)
    scene_idx = int(Path(f).stem.split('_')[-1])
    if has_gt:
        g_s = flat('gt_seal').astype(np.float32) * flat('gt_wrench').astype(np.float32)
    else:
        g_s = np.full_like(s, np.nan)

    total = s * (coll <= cfgs.coll_thresh)                  # inference_mpt.py 의 total_score
    m_col = topk_mask(total, obj_id, cfgs.topk)
    m_noncol = topk_mask(s, obj_id, cfgs.topk)
    n_pts_per_obj.append(np.bincount(obj_id))

    groups['all'].append(s)
    groups['topk_col'].append(s[m_col])
    groups['topk_noncol'].append(s[m_noncol])
    groups['gt_free'].append(s[~gt])
    groups['gt_coll'].append(s[gt])
    gt_groups['all'].append(g_s)
    gt_groups['topk_col'].append(g_s[m_col])
    gt_groups['topk_noncol'].append(g_s[m_noncol])
    gt_groups['gt_free'].append(g_s[~gt])
    gt_groups['gt_coll'].append(g_s[gt])
    unc_all.append(unc)

    b, i, a = region_counts(s)
    per_scene_rows.append({'scene': scene_idx, 'n_obj': int(obj_id.max()) + 1, 'n_points': s.size,
                           'below_0_%': 100 * b / s.size, 'in_0_1_%': 100 * i / s.size, 'above_1_%': 100 * a / s.size,
                           'min': s.min(), 'max': s.max(), 'mean': s.mean()})

groups = {k: np.concatenate(v) for k, v in groups.items()}
gt_groups = {k: np.concatenate(v) for k, v in gt_groups.items()}
unc_all = np.concatenate(unc_all)
S = groups['all']
G = gt_groups['all']
GV = np.isfinite(G)                                        # GT 가 있는 점
per_scene = pd.DataFrame(per_scene_rows).sort_values('scene')
per_scene.to_csv(os.path.join(out_dir, 'per_scene.csv'), index=False, float_format='%.6g')


# ---------------------------------------------------------------- numbers
def summarize(s):
    b, i, a = region_counts(s)
    n = s.size
    mu, sigma = float(s.mean(dtype=np.float64)), float(s.std(dtype=np.float64))
    return {
        'n': n,
        'below_0': b, 'in_0_1': i, 'above_1': a,
        'below_0_%': 100 * b / n, 'in_0_1_%': 100 * i / n, 'above_1_%': 100 * a / n, 'outside_%': 100 * (b + a) / n,
        'min': float(s.min()), 'max': float(s.max()), 'mean': mu, 'std': sigma,
        'p01': float(np.percentile(s, 1)), 'p50': float(np.percentile(s, 50)), 'p99': float(np.percentile(s, 99)),
        # 가우시안이라고 가정했을 때 예상되는 범위 밖 비율 (실제 값과 비교용)
        'gauss_below_0_%': 100 * float(stats.norm.cdf(0, mu, sigma)) if sigma > 0 else float('nan'),
        'gauss_above_1_%': 100 * float(stats.norm.sf(1, mu, sigma)) if sigma > 0 else float('nan'),
    }


summary = {g: summarize(v) for g, v in groups.items() if v.size > 0}

tol_rows = []
for g, v in groups.items():
    if v.size == 0:
        continue
    for eps in cfgs.tols:
        b = (v < -eps).mean() * 100
        a = (v > 1 + eps).mean() * 100
        tol_rows.append({'group': g, 'eps': eps, 'below_%': b, 'above_%': a, 'outside_%': b + a, 'inside_%': 100 - b - a})
tol_df = pd.DataFrame(tol_rows)
tol_df.to_csv(os.path.join(out_dir, 'tolerance.csv'), index=False, float_format='%.6g')

# GT(실제) 분포 + 예측과 비교
gt_summary, region_gt, gt_bin_df = {}, {}, None
if has_gt:
    for g in summary:
        gv = gt_groups[g]
        m = np.isfinite(gv)
        if not m.any():
            continue
        x, y = gv[m], groups[g][m]
        gt_summary[g] = {
            'n_valid': int(m.sum()), 'n_nan': int((~m).sum()),
            'gt_zero_%': 100 * float((x == 0).mean()),
            'gt_mean': float(x.mean()), 'gt_std': float(x.std()), 'gt_p50': float(np.median(x)),
            'gt_p99': float(np.percentile(x, 99)), 'gt_max': float(x.max()),
            'pred_mean': float(y.mean()), 'mae': float(np.abs(y - x).mean()),
            'corr': float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float('nan'),
        }
    for lab, m in [('< 0', S < 0), ('[0, 1]', (S >= 0) & (S <= 1)), ('> 1', S > 1)]:
        mm = m & GV
        n = int(m.sum())
        n_gt_nan = int((m & ~GV).sum())
        region_gt[lab] = {'n': n, 'n_gt': int(mm.sum()), 'n_gt_nan': n_gt_nan,
                          'gt_nan_%': 100 * n_gt_nan / n if n else float('nan'),
                          'gt_zero_%': 100 * int((mm & (G == 0)).sum()) / n if n else float('nan'),
                          'gt_mean': float(G[mm].mean()) if mm.any() else float('nan')}
    edges = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows = []
    bin_defs = [('GT = 0', GV & (G == 0))] + [
        (f'({lo:.1f}, {hi:.1f}]', GV & (G > lo) & (G <= hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    for lab, m in bin_defs:
        n = int(m.sum())
        if n == 0:
            rows.append({'gt_bin': lab, 'n': 0})
            continue
        y, x = S[m], G[m]
        rows.append({'gt_bin': lab, 'n': n, 'n_%': 100 * n / GV.sum(),
                     'pred<0_%': 100 * (y < 0).mean(), 'pred<-1e-3_%': 100 * (y < -1e-3).mean(),
                     'pred>1_%': 100 * (y > 1).mean(), 'pred_mean': y.mean(), 'gt_mean': x.mean(),
                     'mae': np.abs(y - x).mean()})
    gt_bin_df = pd.DataFrame(rows)
    gt_bin_df.to_csv(os.path.join(out_dir, 'gt_bins.csv'), index=False, float_format='%.6g')

with open(os.path.join(out_dir, 'summary.json'), 'w') as fp:
    json.dump({'data_dir': cfgs.data_dir, 'n_scenes': len(files), 'topk': cfgs.topk, 'groups': summary,
               'gt_groups': gt_summary, 'pred_region_gt': region_gt,
               'gt_bins': gt_bin_df.to_dict(orient='records') if gt_bin_df is not None else None}, fp, indent=2)

lines = []
lines.append(f"data_dir : {cfgs.data_dir}")
lines.append(f"scenes   : {len(files)}  ({per_scene['scene'].min()} ~ {per_scene['scene'].max()})")
_np = np.concatenate(n_pts_per_obj)
_f0 = np.load(files[0])
_num_pt = int(_f0['num_pt']) if 'num_pt' in _f0.files else 1024
lines.append(f"pick pts : {'모든 포인트' if _num_pt == 0 else f'{_num_pt}개 샘플링'} | objects {len(_np):,} | "
             f"points/object  min {_np.min():,}  median {int(np.median(_np)):,}  max {_np.max():,}")
lines.append("")
lines.append("=== [0,1] 범위 안/밖 비율 (score = gamma/10, 클램프 전 원본) ===")
hdr = f"{'group':<12} {'N':>12} | {'<0 (%)':>9} {'[0,1] (%)':>10} {'>1 (%)':>9} | {'outside (%)':>11} | {'min':>9} {'max':>9}"
lines.append(hdr)
lines.append('-' * len(hdr))
for g, r in summary.items():
    lines.append(f"{g:<12} {r['n']:>12,} | {r['below_0_%']:>9.3f} {r['in_0_1_%']:>10.3f} {r['above_1_%']:>9.3f} | "
                 f"{r['outside_%']:>11.3f} | {r['min']:>9.4f} {r['max']:>9.4f}")
lines.append("")
lines.append("=== 개수 ===")
for g, r in summary.items():
    lines.append(f"{g:<12} <0: {r['below_0']:>12,}   [0,1]: {r['in_0_1']:>12,}   >1: {r['above_1']:>12,}")
lines.append("")
lines.append("=== 허용오차 eps 별 범위 밖 비율 (s < -eps  or  s > 1+eps) ===")
lines.append("  -> eps=0 과 eps=1e-3 의 차이가 크면, 범위 밖 값 대부분이 경계 근처의 아주 작은 오차라는 뜻")
piv = tol_df.pivot(index='group', columns='eps', values='outside_%').reindex([g for g in groups if g in summary])
lines.append(piv.to_string(float_format=lambda x: f"{x:8.3f}"))
lines.append("")
lines.append("=== 가우시안 fit (mean/std) 이 예측하는 범위 밖 비율 vs 실제 ===")
lines.append(f"{'group':<12} {'mean':>8} {'std':>8} | {'gauss <0':>9} {'real <0':>9} | {'gauss >1':>9} {'real >1':>9}")
for g, r in summary.items():
    lines.append(f"{g:<12} {r['mean']:>8.4f} {r['std']:>8.4f} | {r['gauss_below_0_%']:>9.3f} {r['below_0_%']:>9.3f} | "
                 f"{r['gauss_above_1_%']:>9.3f} {r['above_1_%']:>9.3f}")
lines.append("  -> gauss 와 real 이 크게 다르면 분포가 가우시안이 아님 (fig5 Q-Q plot 참고)")
lines.append("")
if has_gt:
    lines.append("=== 실제(GT) 분포  (GT = seal * wrench, 0~1) vs 예측 ===")
    lines.append(f"{'group':<12} {'N(GT)':>10} {'NaN':>7} | {'GT==0 (%)':>9} {'GT mean':>8} {'GT p50':>7} {'GT max':>7} | "
                 f"{'pred mean':>9} {'MAE':>7} {'corr':>6}")
    for g, r in gt_summary.items():
        lines.append(f"{g:<12} {r['n_valid']:>10,} {r['n_nan']:>7,} | {r['gt_zero_%']:>9.2f} {r['gt_mean']:>8.4f} "
                     f"{r['gt_p50']:>7.4f} {r['gt_max']:>7.4f} | {r['pred_mean']:>9.4f} {r['mae']:>7.4f} {r['corr']:>6.3f}")
    lines.append("  NaN = pick point 가 GT 상 배경(seg=0)에 떨어져 GT wrench 를 계산할 수 없는 점 (예측 seg 와 GT seg 차이)")
    lines.append("")
    lines.append("=== 예측 영역별 실제 GT ===")
    for lab, r in region_gt.items():
        lines.append(f"pred {lab:<7} n={r['n']:>10,} | GT==0: {r['gt_zero_%']:7.2f}%   "
                     f"GT=NaN: {r['gt_nan_%']:7.2f}% ({r['n_gt_nan']:,})   GT mean: {r['gt_mean']:.4f}")
    lines.append("  GT==0/GT=NaN 비율은 해당 예측 영역의 전체 n 기준, GT mean은 유효한 GT 기준")
    lines.append("")
    lines.append("=== GT 구간별 예측의 범위 밖 비율 (gt_bins.csv) ===")
    lines.append(gt_bin_df.to_string(index=False, float_format=lambda x: f"{x:8.3f}"))
    lines.append("")
lines.append("=== 씬별 범위 밖 비율 요약 ===")
lines.append(per_scene[['below_0_%', 'above_1_%']].describe().loc[['mean', 'std', 'min', 'max']].to_string(float_format=lambda x: f"{x:8.3f}"))
text = '\n'.join(lines)
print(text)
with open(os.path.join(out_dir, 'summary.txt'), 'w') as fp:
    fp.write(text + '\n')


# ---------------------------------------------------------------- figures
def subsample(x, n):
    return x if x.size <= n else x[rng.choice(x.size, n, replace=False)]


def pct_label(r):
    return (f"< 0 : {r['below_0_%']:.3f}%  ({r['below_0']:,})\n"
            f"[0,1]: {r['in_0_1_%']:.3f}%  ({r['in_0_1']:,})\n"
            f"> 1 : {r['above_1_%']:.3f}%  ({r['above_1']:,})")


def colored_hist(ax, s, bins, density=True, log=False):
    counts, edges = np.histogram(s, bins=bins, density=density)
    centers = 0.5 * (edges[:-1] + edges[1:])
    colors = np.where(centers < 0, C_BELOW, np.where(centers > 1, C_ABOVE, C_IN))
    ax.bar(edges[:-1], counts, width=np.diff(edges), align='edge', color=colors, edgecolor='#fcfcfb', linewidth=0.3)
    if log:
        ax.set_yscale('log')
    for x in (0, 1):
        ax.axvline(x, color=INK_2, lw=1, ls='--')
    return edges


def region_legend(ax, loc='upper right', with_gt=False):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=C_BELOW, label='pred < 0'), Patch(color=C_IN, label='pred in [0, 1]'), Patch(color=C_ABOVE, label='pred > 1')]
    if with_gt:
        handles.append(Line2D([], [], color=INK, lw=1.8, label='GT (seal × wrench)'))
    return ax.legend(handles=handles, loc=loc)


# fig1: histogram + gaussian fit + KDE
r = summary['all']
# 0 과 1 이 bin 경계에 오도록 정렬 (경계를 걸치는 bin 이 없게)
bw = 1.0 / cfgs.bins
lo = np.floor(min(S.min(), -0.05) / bw) * bw
hi = np.ceil(max(S.max(), 1.05) / bw) * bw
bins = np.arange(lo, hi + bw / 2, bw)
xs = np.linspace(lo, hi, 600)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, log in zip(axes, [False, True]):
    colored_hist(ax, S, bins, density=True, log=log)
    if has_gt and GV.any():
        ax.hist(G[GV], bins=bins, density=True, histtype='step', color=INK, lw=1.8, label='GT (seal × wrench)')
    ax.plot(xs, stats.norm.pdf(xs, r['mean'], r['std']), color=INK_2, lw=1.4, ls='--', label=f"Gaussian fit of pred (μ={r['mean']:.3f}, σ={r['std']:.3f})")
    kde = stats.gaussian_kde(subsample(S, 50_000))
    ax.plot(xs, kde(xs), color=INK_3, lw=1.4, ls=':', label='KDE of pred (blurs the spike at 0)')
    ax.set_xlabel('score  (pred = gamma / 10,  GT = seal × wrench)')
    ax.set_ylabel('density' + (' (log)' if log else ''))
    ax.set_title('Score distribution' + (' — log y (tails visible)' if log else ''))
    if log:
        ax.set_ylim(bottom=max(1e-4, ax.get_ylim()[0]))
axes[0].legend(loc='upper right')
region_legend(axes[1], loc='upper right', with_gt=has_gt)
box = pct_label(r) + (f"\nGT==0: {gt_summary['all']['gt_zero_%']:.2f}%" if 'all' in gt_summary else '')
axes[0].text(0.98, 0.55, box, transform=axes[0].transAxes, ha='right', va='top', family='monospace', fontsize=9,
             bbox=dict(boxstyle='round,pad=0.4', fc='white', ec=GRID))
fig.suptitle(f"Predicted score (bars) vs GT (black step) — all pick points (N={r['n']:,}, {len(files)} scenes)", x=0.01, ha='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig1_histogram_gaussian.png'), dpi=150)
plt.close(fig)

# fig2: ECDF (x=0 에서의 y값 = <0 비율, x=1 에서 1-y = >1 비율)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={'width_ratios': [2, 1, 1]})
styles = {'all': ('-', 'all points'), 'topk_col': ('--', f'top-{cfgs.topk} (collision filtered)'),
          'topk_noncol': (':', f'top-{cfgs.topk} (no filter)')}
for g, (ls, lab) in styles.items():
    v = np.sort(groups[g])
    if v.size == 0:
        continue
    y = np.arange(1, v.size + 1) / v.size
    step = max(1, v.size // 20000)
    for ax in axes:
        ax.plot(v[::step], y[::step], color=INK, ls=ls, lw=1.6, label=lab)
if has_gt and GV.any():
    v = np.sort(G[GV])
    y = np.arange(1, v.size + 1) / v.size
    step = max(1, v.size // 20000)
    for ax in axes:
        ax.plot(v[::step], y[::step], color=INK_3, ls='-', lw=3, alpha=0.8, label='GT (all points)', zorder=1)
for ax in axes:
    ax.axvspan(0, 1, color=C_IN, alpha=0.07, lw=0)
    for x in (0, 1):
        ax.axvline(x, color=INK_2, lw=1, ls='--')
axes[0].set_title('ECDF of predicted score (and GT)')
axes[0].set_xlabel('score'); axes[0].set_ylabel('cumulative fraction')
axes[0].legend(loc='lower right')
eps_view = max(0.02, 3 * abs(np.percentile(S, 0.5)))
axes[1].set_xlim(-eps_view, eps_view); axes[1].set_title('zoom near 0  (y at x=0 → ratio < 0)')
axes[1].set_xlabel('score')
axes[2].set_xlim(1 - eps_view, 1 + eps_view); axes[2].set_title('zoom near 1  (1 − y at x=1 → ratio > 1)')
axes[2].set_xlabel('score')
for g, (ls, lab) in styles.items():
    rr = summary.get(g)
    if rr is None:
        continue
    axes[1].plot([0], [rr['below_0_%'] / 100], 'o', ms=8, color=C_BELOW, mec='white', mew=2)
    axes[2].plot([1], [1 - rr['above_1_%'] / 100], 'o', ms=8, color=C_ABOVE, mec='white', mew=2)
axes[1].set_ylim(0, min(1, max(0.05, summary['all']['below_0_%'] / 100 * 2.5)))
axes[2].set_ylim(max(0, 1 - max(0.05, summary['all']['above_1_%'] / 100 * 2.5)), 1.0005)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig2_ecdf.png'), dpi=150)
plt.close(fig)

# fig3: 범위 밖으로 얼마나 벗어났는지 + 허용오차별 비율
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
dist_below = -S[S < 0]
dist_above = S[S > 1] - 1
all_d = np.concatenate([dist_below, dist_above])
ax = axes[0]
if all_d.size > 0:
    dlo, dhi = max(all_d[all_d > 0].min() if (all_d > 0).any() else 1e-8, 1e-8), max(all_d.max(), 1e-6)
    lbins = np.logspace(np.log10(dlo), np.log10(dhi) + 1e-9, 60)
    if dist_below.size:
        ax.hist(dist_below, bins=lbins, color=C_BELOW, alpha=0.85, label=f'< 0  : distance = −s  (n={dist_below.size:,})')
    if dist_above.size:
        ax.hist(dist_above, bins=lbins, color=C_ABOVE, alpha=0.85, label=f'> 1  : distance = s − 1  (n={dist_above.size:,})')
    ax.set_xscale('log')
    ax.legend(loc='upper left')
else:
    ax.text(0.5, 0.5, 'no out-of-range points', ha='center', va='center', transform=ax.transAxes)
ax.set_xlabel('distance outside [0, 1]  (log)')
ax.set_ylabel('count')
ax.set_title('How far outside the range?')
ax = axes[1]
eps_grid = np.logspace(-7, 0, 120)
Ssorted = np.sort(S)
below_frac = np.searchsorted(Ssorted, -eps_grid, side='left') / S.size * 100
above_frac = (S.size - np.searchsorted(Ssorted, 1 + eps_grid, side='right')) / S.size * 100
ax.plot(eps_grid, below_frac, color=C_BELOW, lw=2, label='< −eps')
ax.plot(eps_grid, above_frac, color=C_ABOVE, lw=2, label='> 1 + eps')
ax.plot(eps_grid, below_frac + above_frac, color=INK, lw=1.6, ls='--', label='total outside')
ax.set_xscale('log')
ax.set_xlabel('tolerance eps  (log)')
ax.set_ylabel('% of points outside [−eps, 1+eps]')
ax.set_title('Out-of-range ratio vs tolerance')
ax.legend(loc='upper right')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig3_outside_magnitude.png'), dpi=150)
plt.close(fig)

# fig4: 씬별 범위 밖 비율 (strict vs eps=1e-3)
eps_scene = 1e-3
scene_eps = []
for f in files:
    sc = np.load(f)['score']
    scene_eps.append(((sc < -eps_scene).mean() * 100, (sc > 1 + eps_scene).mean() * 100))
scene_eps = np.array(scene_eps)
fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.32 * len(per_scene) + 2), 7.2), sharex=True)
x = np.arange(len(per_scene))
panels = [(per_scene['below_0_%'].values, per_scene['above_1_%'].values, 'strict:  s < 0  or  s > 1'),
          (scene_eps[:, 0], scene_eps[:, 1], f'with tolerance:  s < −{eps_scene:g}  or  s > 1 + {eps_scene:g}')]
for ax, (b, a, title) in zip(axes, panels):
    ax.bar(x, b, color=C_BELOW, label='< 0', edgecolor='#fcfcfb', linewidth=1)
    ax.bar(x, a, bottom=b, color=C_ABOVE, label='> 1', edgecolor='#fcfcfb', linewidth=1)
    ax.axhline((b + a).mean(), color=INK, lw=1, ls='--')
    ax.text(len(x) - 0.5, (b + a).mean(), f' mean {(b + a).mean():.3f}%', va='bottom', ha='right', color=INK, fontsize=9)
    ax.set_ylabel('% of points outside')
    ax.set_title(title, loc='left')
    ax.set_ylim(0, max(1e-3, (b + a).max()) * 1.15)
axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1.12), ncol=2)
axes[1].set_xticks(x)
axes[1].set_xticklabels(per_scene['scene'].values, rotation=90, fontsize=8)
axes[1].set_xlabel('scene')
fig.suptitle('Per-scene out-of-range ratio', x=0.01, ha='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig4_per_scene.png'), dpi=150)
plt.close(fig)

# fig5: Q-Q plot vs normal
fig, ax = plt.subplots(figsize=(5.6, 5.2))
qs = np.sort(subsample(S, 20_000))
theo = stats.norm.ppf((np.arange(1, qs.size + 1) - 0.5) / qs.size, r['mean'], r['std'])
ax.scatter(theo, qs, s=4, color=C_IN, alpha=0.5, lw=0)
lim = [min(theo.min(), qs.min()), max(theo.max(), qs.max())]
ax.plot(lim, lim, color=INK, lw=1.2, ls='--', label='perfect Gaussian')
for y0 in (0, 1):
    ax.axhline(y0, color=INK_2, lw=0.8, ls=':')
ax.set_xlabel('theoretical quantile  N(μ, σ)')
ax.set_ylabel('observed score quantile')
ax.set_title('Normal Q-Q plot (off the line → not Gaussian)')
ax.legend(loc='upper left')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig5_qq_normal.png'), dpi=150)
plt.close(fig)

# fig6: 점수 vs 불확실성
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [1.6, 1]})
sel = rng.choice(S.size, min(S.size, cfgs.max_plot_points), replace=False)
u = unc_all[sel]
u_pos = np.clip(u, 1e-6, None)
cmap = LinearSegmentedColormap.from_list('blue_seq', ['#cde2fb', '#86b6ef', '#2a78d6', '#1c5cab', '#0d366b'])
ax = axes[0]
h = ax.hist2d(S[sel], np.log10(u_pos), bins=[120, 100], cmap=cmap, cmin=1,
              norm=matplotlib.colors.LogNorm())
fig.colorbar(h[3], ax=ax, label='count (log)')
for x0 in (0, 1):
    ax.axvline(x0, color=INK, lw=1, ls='--')
ax.set_xlabel('predicted score')
ax.set_ylabel('log10(aleatoric + epistemic)')
ax.set_title('Score vs total uncertainty')
ax = axes[1]
masks = [('< 0', S < 0, C_BELOW), ('[0, 1]', (S >= 0) & (S <= 1), C_IN), ('> 1', S > 1, C_ABOVE)]
data, labs, cols = [], [], []
for lab, m, c in masks:
    if m.any():
        data.append(np.log10(np.clip(subsample(unc_all[m], 100_000), 1e-6, None)))
        labs.append(f"{lab}\n(n={int(m.sum()):,})")
        cols.append(c)
bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.5)
for patch, c in zip(bp['boxes'], cols):
    patch.set_facecolor(c); patch.set_edgecolor(INK_2)
for med in bp['medians']:
    med.set_color(INK)
ax.set_xticks(range(1, len(labs) + 1))
ax.set_xticklabels(labs)
ax.set_ylabel('log10(aleatoric + epistemic)')
ax.set_title('Uncertainty by score region')
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig6_score_vs_uncertainty.png'), dpi=150)
plt.close(fig)

# fig7: 예측 vs 실제(GT)
if has_gt and GV.any():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={'width_ratios': [1.25, 1.2, 1]})
    ax = axes[0]
    sel = np.flatnonzero(GV)
    sel = sel if sel.size <= cfgs.max_plot_points else rng.choice(sel, cfgs.max_plot_points, replace=False)
    h = ax.hist2d(G[sel], S[sel], bins=[100, 120], cmap=cmap, cmin=1, norm=matplotlib.colors.LogNorm())
    fig.colorbar(h[3], ax=ax, label='count (log)')
    lim = [min(0, S[sel].min()), max(1, S[sel].max())]
    ax.plot([0, 1], [0, 1], color=INK, lw=1.2, ls='--', label='pred = GT')
    for y0 in (0, 1):
        ax.axhline(y0, color=INK_2, lw=0.8, ls=':')
    ax.set_xlabel('GT score (seal × wrench)')
    ax.set_ylabel('predicted score')
    ax.set_title(f"Pred vs GT  (corr={gt_summary['all']['corr']:.3f}, MAE={gt_summary['all']['mae']:.4f})")
    ax.legend(loc='upper left')

    ax = axes[1]
    df = gt_bin_df[gt_bin_df['n'] > 0]
    xb = np.arange(len(df))
    ax.bar(xb, df['pred<0_%'], color=C_BELOW, label='pred < 0', edgecolor='#fcfcfb', linewidth=1)
    ax.bar(xb, df['pred>1_%'], bottom=df['pred<0_%'], color=C_ABOVE, label='pred > 1', edgecolor='#fcfcfb', linewidth=1)
    ax.plot(xb, df['pred<-1e-3_%'], 'o', ms=8, color=INK, mec='white', mew=2, label='pred < −1e-3')
    for xi, (n, v) in enumerate(zip(df['n'], df['pred<0_%'] + df['pred>1_%'])):
        ax.text(xi, v, f"{v:.1f}%", ha='center', va='bottom', fontsize=8, color=INK)
    ax.set_xticks(xb)
    ax.set_xticklabels([f"{b}\n(n={n:,})" for b, n in zip(df['gt_bin'], df['n'])], rotation=45, ha='right', fontsize=8)
    ax.set_xlabel('GT score bin')
    ax.set_ylabel('% of points in bin')
    ax.set_title('Out-of-range prediction ratio by GT bin')
    ax.legend(loc='upper right')

    ax = axes[2]
    zb = np.arange(np.floor(min(S.min(), -0.02) / bw) * bw, 1.0 + bw, bw)
    ax.hist(S[GV & (G == 0)], bins=zb, density=True, histtype='step', color=INK, lw=1.8,
            label=f"GT = 0  (n={int((GV & (G == 0)).sum()):,})")
    ax.hist(S[GV & (G > 0)], bins=zb, density=True, histtype='step', color=INK_3, lw=1.8, ls='--',
            label=f"GT > 0  (n={int((GV & (G > 0)).sum()):,})")
    ax.axvspan(zb[0], 0, color=C_BELOW, alpha=0.12, lw=0)
    for x0 in (0, 1):
        ax.axvline(x0, color=INK_2, lw=1, ls='--')
    ax.set_yscale('log')
    ax.set_xlabel('predicted score')
    ax.set_ylabel('density (log)')
    ax.set_title('Predicted score: GT = 0 vs GT > 0')
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'fig7_pred_vs_gt.png'), dpi=150)
    plt.close(fig)

print(f"\nsaved to {out_dir}")
