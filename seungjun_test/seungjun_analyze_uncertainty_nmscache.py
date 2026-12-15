"""
analyze_nms_error_uncertainty.py 가 저장한 후보 캐시(scene_XXXX/samples.csv.gz)로
Sparsification curve + Coverage calibration 을 계산하는 스크립트. (다시 추론할 필요 없음)

error_vs_total.png 의 4개 패널과 같은 후보 집합을 그대로 사용
  top200_no_nms  : 좌측 상단  (Up to 200 valid / instance / No NMS)
  top200_nms     : 우측 상단  (Up to 200 valid / instance / NMS)      <- 기본
  all1024_no_nms : 좌측 하단  (All valid sampled points / No NMS)
  all1024_nms    : 우측 하단  (All valid sampled points / NMS)        <- 기본

캐시에 들어 있는 값 (analyze_nms_error_uncertainty.py 정의 그대로)
  pred_score = gamma / 10,  total = aleatoric + epistemic (이미 /100 된 score 단위 분산)
  gt_score   = data_analyze_eval_utils 의 smoothness * wrench, GT collision 이면 0  (평가 코드 GT)
  gamma, v, alpha, beta 원래 NIG 값이 있어서 Student-t 예측구간도 계산 가능

① Sparsification : total 이 큰 후보부터 제거 -> 남은 후보 RMSE, random / oracle 과 비교 (AUSE, AURG)
② Coverage       : p% 예측구간 안에 GT 가 들어오는 비율
     Gaussian  : mu ± z * sqrt(total)
     Student-t : df = 2α, scale = sqrt(β(1+v) / (vα)) / 10  (NIG 예측분포 그대로)
공통: 모든 frame 의 후보를 split 단위로 모아서 계산, all / GT=0 / GT>0 따로 보고
     (GT=0 에는 GT collision 후보가 포함됨. GT collision 만 따로 보려면 'GT coll' subset)

출력 (기본: experiment/seungjun_test/uncertainty_analysis/nms_cache/)
  summary_nmscache.txt / .json, sparsification_nmscache.csv, coverage_nmscache.csv
  fig_c1_sparsification_<label>.png  : 행 = 후보 집합, 열 = subset
  fig_c2_sparsification_compare.png  : 정규화 비교 (1 아래 = random 보다 좋음)
  fig_c3_coverage_<label>.png        : 명목 vs 실제 포함률 (Gaussian 점선 / Student-t 실선)

사용 예:
  python experiment/seungjun_test/seungjun_analyze_uncertainty_nmscache.py \\
      --cache_dirs experiment/nms_error_uncertainty/test_novel/realsense/pred_noncollision_raw_le_0p5 \\
      --labels novel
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

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent
MODES = ['top200_no_nms', 'top200_nms', 'all1024_no_nms', 'all1024_nms']
MODE_NAMES = {'top200_no_nms': 'Top-200 / No NMS', 'top200_nms': 'Top-200 / NMS',
              'all1024_no_nms': 'All sampled / No NMS', 'all1024_nms': 'All sampled / NMS'}

parser = argparse.ArgumentParser()
parser.add_argument('--cache_dirs', nargs='+', required=True, help='scene_XXXX/samples.csv.gz 가 있는 폴더 (split 별)')
parser.add_argument('--labels', nargs='*', default=None)
parser.add_argument('--modes', nargs='+', default=['top200_nms', 'all1024_nms'], choices=MODES)
parser.add_argument('--out_dir', default=str(SEUNGJUN_TEST_DIR / 'uncertainty_analysis' / 'nms_cache'))
parser.add_argument('--n_random', type=int, default=20)
parser.add_argument('--levels', type=float, nargs='*', default=[0.5, 0.8, 0.9, 0.95])
cfgs = parser.parse_args()
labels = cfgs.labels or [Path(d.rstrip('/')).parent.parent.name for d in cfgs.cache_dirs]
assert len(labels) == len(cfgs.cache_dirs)
os.makedirs(cfgs.out_dir, exist_ok=True)

# ---------------------------------------------------------------- style
SPLIT_COLORS = ['#2a78d6', '#eb6834', '#1baf7a']
MODE_LS = {'top200_nms': '-', 'all1024_nms': '--', 'top200_no_nms': '-.', 'all1024_no_nms': ':'}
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

# ---------------------------------------------------------------- load
COLS = ['scene_id', 'ann_id', 'pred_score', 'v', 'alpha', 'beta', 'total', 'gt_score', 'gt_collision'] + MODES


def load_cache(cache_dir):
    files = sorted(glob.glob(os.path.join(cache_dir, 'scene_*', 'samples.csv.gz')))
    if not files:
        raise FileNotFoundError(f'no scene_*/samples.csv.gz in {cache_dir}')
    parts = []
    for f in tqdm(files, desc=Path(cache_dir).name, leave=False):
        df = pd.read_csv(f, usecols=lambda c: c in COLS)
        for m in MODES:
            if m in df:
                df[m] = df[m].astype(str).str.lower().eq('true') if df[m].dtype == object else df[m].astype(bool)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df = df[np.isfinite(df['gt_score']) & np.isfinite(df['total']) & (df['total'] > 0)]
    return df, {'n_scenes': len(files), 'scenes': sorted(df['scene_id'].unique().tolist()),
                'n_frames': int(df.groupby(['scene_id', 'ann_id']).ngroups)}


# ---------------------------------------------------------------- ① sparsification
FRACS = np.linspace(0, 0.99, 100)
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def remaining_rmse(sq_err, order_keep_first):
    cs = np.cumsum(sq_err[order_keep_first], dtype=np.float64)
    n_keep = np.maximum(1, np.round(len(sq_err) * (1 - FRACS)).astype(np.int64))
    return np.sqrt(cs[n_keep - 1] / n_keep)


def sparsification(mu, var, gt, n_random, seed=0):
    rng = np.random.default_rng(seed)
    sq = (mu - gt) ** 2
    tie = rng.random(len(sq))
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
    sub = rng.choice(len(sq), 2_000_000, replace=False) if len(sq) > 2_000_000 else slice(None)
    m['spearman'] = float(stats.spearmanr(var[sub], np.abs(mu - gt)[sub]).correlation) if len(sq) > 2 else float('nan')
    return curves, m


# ---------------------------------------------------------------- ② coverage
P_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


def coverage(mu, gt, var, v, alpha, beta, levels):
    grid = np.union1d(P_GRID, levels)
    res = np.abs(gt - mu)
    out = {'grid': grid}
    # Gaussian (total variance)
    sig = np.sqrt(var)
    r = np.sort(res / sig)
    zq = stats.norm.ppf((1 + grid) / 2)
    out['gauss'] = np.searchsorted(r, zq, side='right') / len(r)
    out['gauss_width'] = 2 * zq * sig.mean()
    # Student-t (df = 2α, scale² = β(1+v)/(vα), score 단위로 /100)
    df_ = 2 * alpha
    scale = np.sqrt(beta * (1 + v) / (v * alpha)) / 10.0
    u = res / scale                                       # |t| 통계량
    # |T| <= t_q  <=>  2*cdf(u) - 1 <= p  ->  점별 "필요 수준" 을 구해서 분포로
    need = 2 * stats.t.cdf(u, df_) - 1
    need_sorted = np.sort(need)
    out['student'] = np.searchsorted(need_sorted, grid, side='right') / len(need)
    out['student_width'] = np.array([2 * np.mean(stats.t.ppf((1 + p) / 2, df_) * scale) for p in grid])
    out['gauss_err'] = float(np.mean(np.abs(out['gauss'] - grid)))
    out['student_err'] = float(np.mean(np.abs(out['student'] - grid)))
    out['alpha_median'] = float(np.median(alpha))
    out['alpha_p10_p90'] = [float(np.percentile(alpha, 10)), float(np.percentile(alpha, 90))]
    return out


# ---------------------------------------------------------------- run
SUBSETS = [('all', None), ('GT=0', 'zero'), ('GT>0', 'pos'), ('GT coll', 'coll')]
results, sp_rows, cov_rows = {}, [], []
for lab, cdir in zip(labels, cfgs.cache_dirs):
    print(f'[{lab}] loading {cdir}')
    df, info = load_cache(cdir)
    print(f"[{lab}] scenes {info['scenes']}, frames {info['n_frames']:,}, rows {len(df):,}")
    results[lab] = {'info': info, 'modes': {}}
    for mode in cfgs.modes:
        d = df[df[mode]]
        mu = d['pred_score'].to_numpy(np.float64); gt = d['gt_score'].to_numpy(np.float64)
        var = d['total'].to_numpy(np.float64)
        v, al, be = (d[c].to_numpy(np.float64) for c in ('v', 'alpha', 'beta'))
        coll = d['gt_collision'].astype(str).str.lower().eq('true').to_numpy() if d['gt_collision'].dtype == object \
            else d['gt_collision'].astype(bool).to_numpy()
        results[lab]['modes'][mode] = {'n_per_frame': len(d) / max(1, info['n_frames']), 'subsets': {}}
        for sname, key in SUBSETS:
            m = {None: np.ones(len(d), bool), 'zero': gt == 0, 'pos': gt > 0, 'coll': coll}[key]
            if m.sum() < 20:
                continue
            curves, met = sparsification(mu[m], var[m], gt[m], cfgs.n_random)
            cv = coverage(mu[m], gt[m], var[m], v[m], al[m], be[m], cfgs.levels)
            results[lab]['modes'][mode]['subsets'][sname] = {'curves': curves, 'm': met, 'cov': cv}
            for k in ('uncertainty', 'random', 'oracle'):
                for f, y in zip(FRACS, curves[k]):
                    sp_rows.append({'split': lab, 'mode': mode, 'subset': sname, 'method': k, 'frac_removed': f, 'rmse': y})
            for i, p in enumerate(cv['grid']):
                cov_rows.append({'split': lab, 'mode': mode, 'subset': sname, 'nominal': p,
                                 'gauss': cv['gauss'][i], 'student_t': cv['student'][i],
                                 'gauss_width': cv['gauss_width'][i], 'student_width': cv['student_width'][i]})
pd.DataFrame(sp_rows).to_csv(os.path.join(cfgs.out_dir, 'sparsification_nmscache.csv'), index=False, float_format='%.6g')
pd.DataFrame(cov_rows).to_csv(os.path.join(cfgs.out_dir, 'coverage_nmscache.csv'), index=False, float_format='%.6g')

# ---------------------------------------------------------------- text
L = ['캐시: analyze_nms_error_uncertainty.py samples.csv.gz (GT = 평가 코드 smoothness*wrench, collision 이면 0)',
     '불확실성 = total (aleatoric + epistemic, score 단위 분산), RMSE: score 단위', '']
for lab in labels:
    info = results[lab]['info']
    L.append(f"################ {lab}  (scenes {info['scenes'][0]}~{info['scenes'][-1]}, {info['n_scenes']} scenes, {info['n_frames']:,} frames)")
    for mode, mr in results[lab]['modes'].items():
        L.append(f"[{MODE_NAMES[mode]}]  frame 당 후보 {mr['n_per_frame']:.1f}")
        L.append(f"  ① {'subset':<7} {'N':>9} {'RMSE':>7} | {'AUSE':>7} {'AURG':>7} | {'AUSE/R0':>7} {'AURG/R0':>7} | "
                 f"{'rm30% unc':>9} {'random':>7} {'oracle':>7} | {'spearman':>8}")
        for sname, r in mr['subsets'].items():
            m = r['m']; q = m['rmse@remove30%']
            L.append(f"     {sname:<7} {m['n']:>9,} {m['rmse_full']:>7.4f} | {m['AUSE']:>7.4f} {m['AURG']:>7.4f} | "
                     f"{m['AUSE_norm']:>7.3f} {m['AURG_norm']:>7.3f} | {q['uncertainty']:>9.4f} {q['random']:>7.4f} "
                     f"{q['oracle']:>7.4f} | {m['spearman']:>8.3f}")
        L.append(f"  ② {'subset':<7} " + ' '.join(f"{'nominal ' + str(int(p * 100)) + '% (G / t)':<22}" for p in cfgs.levels)
                 + f" {'|cov-p| G':>9} {'|cov-p| t':>9} {'alpha med':>9}")
        for sname, r in mr['subsets'].items():
            cv = r['cov']; cells = []
            for p in cfgs.levels:
                i = int(np.argmin(np.abs(cv['grid'] - p)))
                cells.append(f"{cv['gauss'][i] * 100:5.1f}% / {cv['student'][i] * 100:5.1f}%       ")
            L.append(f"     {sname:<7} " + ' '.join(cells) + f" {cv['gauss_err']:>9.4f} {cv['student_err']:>9.4f} {cv['alpha_median']:>9.3f}")
    L.append('  ① AURG > 0 : random 보다 나음 / ② 실제 > 명목 = 구간이 넓음, 실제 < 명목 = 구간이 좁음 (G = Gaussian, t = Student-t)')
    L.append('')
text = '\n'.join(L)
print(text)
with open(os.path.join(cfgs.out_dir, 'summary_nmscache.txt'), 'w') as fp:
    fp.write(text + '\n')
with open(os.path.join(cfgs.out_dir, 'summary_nmscache.json'), 'w') as fp:
    json.dump({lab: {'info': results[lab]['info'],
                     'modes': {mode: {'n_per_frame': mr['n_per_frame'],
                                      'subsets': {s: {'sparsification': r['m'],
                                                      'coverage': {k: (np.asarray(r['cov'][k]).tolist() if not isinstance(r['cov'][k], float) else r['cov'][k])
                                                                   for k in ('grid', 'gauss', 'student', 'gauss_err', 'student_err', 'alpha_median', 'alpha_p10_p90')}}
                                                  for s, r in mr['subsets'].items()}}
                               for mode, mr in results[lab]['modes'].items()}}
               for lab in labels}, fp, indent=2)

# ---------------------------------------------------------------- figures
subset_names = [s for s, _ in SUBSETS]
x = FRACS * 100
for lab in labels:
    modes = list(results[lab]['modes'])
    # fig_c1
    fig, axes = plt.subplots(len(modes), len(subset_names), figsize=(4.8 * len(subset_names), 4.2 * len(modes)), squeeze=False)
    for i, mode in enumerate(modes):
        for j, sname in enumerate(subset_names):
            ax = axes[i][j]
            r = results[lab]['modes'][mode]['subsets'].get(sname)
            if r is None:
                ax.set_axis_off(); continue
            c, m = r['curves'], r['m']
            ax.fill_between(x, c['random_min'], c['random_max'], color=INK_3, alpha=0.2, lw=0)
            ax.plot(x, c['random'], color=INK_3, lw=1.8, label=f'random ({cfgs.n_random} seeds, min–max band)')
            ax.plot(x, c['oracle'], color=INK, lw=1.6, ls='--', label='oracle (true error)')
            ax.plot(x, c['uncertainty'], color=C_UNC, lw=2.2, label='total uncertainty')
            ax.set_title(f"{MODE_NAMES[mode]} — {sname}  (n={m['n']:,})\n"
                         f"AUSE={m['AUSE']:.4f}  AURG={m['AURG']:.4f}  ρ={m['spearman']:.3f}", fontsize=10)
            ax.set_xlabel('% of candidates removed (highest uncertainty first)')
            ax.set_ylabel('RMSE of remaining (score units)')
            ax.set_ylim(bottom=0)
    axes[0][0].legend(loc='lower left', fontsize=8)
    fig.suptitle(f'Sparsification — {lab}  (cache: analyze_nms_error_uncertainty, GT = eval GT with collision = 0)',
                 x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(cfgs.out_dir, f'fig_c1_sparsification_{lab}.png'), dpi=150)
    plt.close(fig)

    # fig_c3 coverage
    fig, axes = plt.subplots(len(modes), len(subset_names), figsize=(4.8 * len(subset_names), 4.4 * len(modes)), squeeze=False)
    for i, mode in enumerate(modes):
        for j, sname in enumerate(subset_names):
            ax = axes[i][j]
            r = results[lab]['modes'][mode]['subsets'].get(sname)
            if r is None:
                ax.set_axis_off(); continue
            cv = r['cov']
            ax.plot([0, 1], [0, 1], color=INK_3, lw=1.5, ls='--', label='ideal')
            ax.plot(cv['grid'], cv['student'], color=C_UNC, lw=2.2, marker='o', ms=4, label=f"Student-t (|cov−p|={cv['student_err']:.3f})")
            ax.plot(cv['grid'], cv['gauss'], color=INK_2, lw=1.6, ls=':', marker='s', ms=3, label=f"Gaussian (|cov−p|={cv['gauss_err']:.3f})")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
            ax.set_title(f"{MODE_NAMES[mode]} — {sname}  (n={r['m']['n']:,}, α med {cv['alpha_median']:.2f})", fontsize=10)
            ax.set_xlabel('nominal coverage p')
            ax.set_ylabel('observed fraction of GT inside')
            ax.legend(loc='upper left', fontsize=8)
    fig.suptitle(f'Coverage calibration — {lab}  (above diagonal = too wide, below = too narrow)', x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(cfgs.out_dir, f'fig_c3_coverage_{lab}.png'), dpi=150)
    plt.close(fig)

# fig_c2 compare
fig, axes = plt.subplots(1, len(subset_names), figsize=(4.8 * len(subset_names), 4.6), squeeze=False)
for ax, sname in zip(axes[0], subset_names):
    for i, lab in enumerate(labels):
        for mode in cfgs.modes:
            r = results[lab]['modes'].get(mode, {}).get('subsets', {}).get(sname)
            if r is None:
                continue
            c = r['curves']; base = c['uncertainty'][0]
            ax.plot(x, c['uncertainty'] / base, color=SPLIT_COLORS[i % 3], ls=MODE_LS[mode], lw=2, label=f'{lab} — {MODE_NAMES[mode]}')
    ax.axhline(1.0, color=INK_3, lw=1.5, label='random (expected)')
    ax.set_title(sname)
    ax.set_xlabel('% of candidates removed (highest uncertainty first)')
    ax.set_ylabel('RMSE / RMSE at 0% removed')
    ax.set_ylim(bottom=0)
axes[0][0].legend(loc='lower left', fontsize=8)
fig.suptitle('Sparsification — comparison (normalized; below 1 = better than random)', x=0.01, ha='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(cfgs.out_dir, 'fig_c2_sparsification_compare.png'), dpi=150)
plt.close(fig)

print(f'\nsaved to {cfgs.out_dir}')
