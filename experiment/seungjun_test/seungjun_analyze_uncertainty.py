"""
불확실성 검증 스크립트 (seungjun_collect_score_range.py 로 저장한 결과 사용, GT 필요)

① Sparsification curve : 불확실성이 실제 오차가 큰 예측을 골라내는가
   - 불확실성이 큰 점부터 일정 비율씩 제거 -> 남은 점의 RMSE(pred vs GT)
   - 비교: random 제거 (여러 seed 평균), oracle 제거 (실제 오차가 큰 점부터)
   - AUSE : uncertainty 곡선 - oracle 곡선 면적 (작을수록 좋음, 0 = oracle 과 동일)
   - AURG : random 곡선 - uncertainty 곡선 면적 (클수록 좋음, >0 이면 random 보다 나음)
② Coverage calibration : 예측구간의 크기가 적절한가
   - 가우시안 근사 (자유도 없이, total variance 만 사용):
       mu = gamma/10,  sigma = sqrt((aleatoric + epistemic) / 100)
       p% 구간 = mu ± z_{(1+p)/2} * sigma   ->  GT 가 구간 안에 들어오는 비율
   - 명목 포함률 vs 실제 포함률 (대각선에 가까울수록 좋음), 평균 구간 폭(sharpness)
   - Student-t (df = 2α) 가 아니라 분산을 맞춘 가우시안 근사임 (α 를 저장하지 않았기 때문)

공통
  - 불확실성은 inference_mpt.py 의 min-max 정규화 전 원래 값 (aleatoric + epistemic) 사용
  - GT 가 유효한 점만 평가 (GT 가 배경인 점 제외), all / GT=0 / GT>0 을 나눠서 보고
  - --data_dirs 에 split 별 폴더를 여러 개 주면 split 별로 따로 계산하고 같이 그림
  - GT = seal * wrench (학습 target). --gt_zero_on_collision 을 주면 GT collision 인 점은 GT = 0 (평가 코드 방식)
    (GT collision 은 suction/*.npz 의 collision 라벨. 배경이라 GT 가 NaN 인 점은 그대로 제외)

출력 (기본: experiment/seungjun_test/uncertainty_analysis/, --gt_zero_on_collision 이면 uncertainty_analysis_gtcoll0/)
  summary_uncertainty.txt / .json
  sparsification.csv, coverage.csv
  fig_u1_sparsification_<label>.png     : split 별 sparsification (all / GT=0 / GT>0)
  fig_u1_sparsification_compare.png     : split 비교 (RMSE 를 제거 전 값으로 정규화)
  fig_u2_coverage.png                   : 명목 vs 실제 포함률, 평균 구간 폭
  fig_u3_standardized_residual.png      : (GT - mu) / sigma 분포 vs N(0,1)

사용 예:
  python experiment/seungjun_test/seungjun_analyze_uncertainty.py \\
      --data_dirs experiment/seungjun_test/score_range/test_seen_realsense_numpt1024 \\
                  experiment/seungjun_test/score_range/test_similar_realsense_numpt1024 \\
                  experiment/seungjun_test/score_range/test_novel_realsense_numpt1024 \\
      --labels seen similar novel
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

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument('--data_dirs', nargs='+', required=True, help='split 별 scene_XXXX.npz 폴더')
parser.add_argument('--labels', nargs='*', default=None, help='split 이름 (기본: 폴더 이름)')
parser.add_argument('--out_dir', default=None, help='기본: uncertainty_analysis (옵션에 따라 _gtcoll0)')
parser.add_argument('--gt_zero_on_collision', action='store_true',
                    help='GT collision(label collision) 인 점의 GT 를 0 으로 (평가 코드처럼). 기본: 학습 target 그대로 (seal*wrench)')
parser.add_argument('--max_points', type=int, default=30_000_000,
                    help='split 당 사용할 최대 점 수 (넘으면 균일 랜덤 서브샘플)')
parser.add_argument('--n_random', type=int, default=5, help='random 제거 곡선 seed 수')
parser.add_argument('--levels', type=float, nargs='*', default=[0.5, 0.8, 0.9, 0.95], help='표에 보고할 예측구간 수준')
cfgs = parser.parse_args()
labels = cfgs.labels or [Path(d.rstrip('/')).name for d in cfgs.data_dirs]
assert len(labels) == len(cfgs.data_dirs), '--labels 개수가 --data_dirs 와 다름'
if cfgs.out_dir is None:
    cfgs.out_dir = str(SEUNGJUN_TEST_DIR / ('uncertainty_analysis_gtcoll0' if cfgs.gt_zero_on_collision else 'uncertainty_analysis'))
os.makedirs(cfgs.out_dir, exist_ok=True)

# ---------------------------------------------------------------- style
SPLIT_COLORS = ['#2a78d6', '#eb6834', '#1baf7a']   # split 1, 2, 3 (4개 이상이면 선 스타일로 구분)
SPLIT_LS = ['-', '-', '-', '--', '--', '--', ':', ':', ':']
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


def split_style(i):
    return SPLIT_COLORS[i % 3], SPLIT_LS[i % len(SPLIT_LS)]


# ---------------------------------------------------------------- load
def load_split(data_dir, max_points, gt_zero_on_collision=False, seed=0):
    files = sorted(glob.glob(os.path.join(data_dir, 'scene_*.npz')))
    if not files:
        raise FileNotFoundError(f'no scene_*.npz in {data_dir}')
    sizes = []
    for f in files:
        d = np.load(f)
        if 'gt_seal' not in d.files:
            raise KeyError(f'{f} 에 GT 가 없음 -> seungjun_collect_score_range.py 로 다시 저장 필요')
        sizes.append(int(d['obj_npts'].sum()) if 'obj_npts' in d.files else d['score'].size)
    keep_p = min(1.0, max_points / max(1, sum(sizes)))
    rng = np.random.default_rng(seed)
    mu, var, gt = [], [], []
    for f in files:
        d = np.load(f)
        s = d['score'].reshape(-1).astype(np.float32)
        v = (d['aleatoric'].reshape(-1).astype(np.float32) + d['epistemic'].reshape(-1).astype(np.float32)) / 100.0
        g = d['gt_seal'].reshape(-1).astype(np.float32) * d['gt_wrench'].reshape(-1).astype(np.float32)
        if gt_zero_on_collision:                      # 충돌이면 GT = 0 (NaN 은 유지)
            g = np.where(d['gt_coll'].reshape(-1).astype(bool) & np.isfinite(g), 0.0, g).astype(np.float32)
        m = np.isfinite(g) & np.isfinite(v) & (v > 0)
        if keep_p < 1.0:
            m &= rng.random(len(s)) < keep_p
        mu.append(s[m]); var.append(v[m]); gt.append(g[m])
    return (np.concatenate(mu), np.concatenate(var), np.concatenate(gt),
            {'n_scenes': len(files), 'n_total': sum(sizes), 'keep_p': keep_p})


# ---------------------------------------------------------------- ① sparsification
FRACS = np.linspace(0, 0.99, 100)                    # 제거 비율


def remaining_rmse(sq_err, order_keep_first):
    """order_keep_first: 마지막까지 남는 점이 앞에 오도록 정렬된 인덱스. 앞에서부터 (1-f) 만큼 남긴 RMSE"""
    cs = np.cumsum(sq_err[order_keep_first], dtype=np.float64)
    n = len(sq_err)
    n_keep = np.maximum(1, np.round(n * (1 - FRACS)).astype(np.int64))
    return np.sqrt(cs[n_keep - 1] / n_keep)


def sparsification(mu, var, gt, n_random, seed=0):
    rng = np.random.default_rng(seed)
    sq = (mu.astype(np.float64) - gt) ** 2
    tie = rng.random(len(sq))                        # float16 불확실성 동률을 랜덤하게 깨기
    curves = {
        'uncertainty': remaining_rmse(sq, np.lexsort((tie, var))),    # 불확실성 작은 점이 남음
        'oracle': remaining_rmse(sq, np.lexsort((tie, sq))),          # 오차 작은 점이 남음
    }
    rand = np.stack([remaining_rmse(sq, rng.permutation(len(sq))) for _ in range(n_random)])
    curves['random'] = rand.mean(0)
    curves['random_min'], curves['random_max'] = rand.min(0), rand.max(0)
    _trapz = getattr(np, 'trapezoid', None) or np.trapz
    area = lambda y: float(_trapz(y, FRACS))
    metrics = {
        'n': int(len(sq)), 'rmse_full': float(curves['uncertainty'][0]),
        'AUSE': area(curves['uncertainty'] - curves['oracle']),
        'AURG': area(curves['random'] - curves['uncertainty']),
    }
    for f in (0.1, 0.3, 0.5):
        i = int(round(f * 100))
        metrics[f'rmse@remove{int(f * 100)}%'] = {k: float(curves[k][i]) for k in ('uncertainty', 'random', 'oracle')}
    # 정규화 (제거 전 RMSE 대비) 버전: split / subset 간 비교용
    base = curves['uncertainty'][0]
    metrics['AUSE_norm'] = metrics['AUSE'] / base if base > 0 else float('nan')
    metrics['AURG_norm'] = metrics['AURG'] / base if base > 0 else float('nan')
    return curves, metrics


# ---------------------------------------------------------------- ② coverage (가우시안 근사)
P_GRID = np.round(np.arange(0.05, 1.0, 0.05), 2)


def coverage(mu, var, gt, levels):
    sigma = np.sqrt(var.astype(np.float64))
    r = np.abs(gt.astype(np.float64) - mu) / sigma  # 표준화 잔차의 절대값
    r_sorted = np.sort(r)
    grid = np.union1d(P_GRID, levels)
    z = stats.norm.ppf((1 + grid) / 2)
    cov = np.searchsorted(r_sorted, z, side='right') / len(r)
    width = 2 * z * sigma.mean()
    cal_err = float(np.mean(np.abs(cov - grid)))    # 평균 |실제 - 명목|
    zsigned = (gt.astype(np.float64) - mu) / sigma
    return {'grid': grid, 'coverage': cov, 'width': width, 'cal_err': cal_err,
            'z_signed': zsigned, 'sigma_mean': float(sigma.mean()), 'sigma_median': float(np.median(sigma))}


# ---------------------------------------------------------------- run
SUBSETS = [('all', None), ('GT=0', 'zero'), ('GT>0', 'pos')]
results = {}
sp_rows, cov_rows = [], []
for lab, ddir in zip(labels, cfgs.data_dirs):
    print(f'[{lab}] loading {ddir}')
    mu, var, gt, info = load_split(ddir, cfgs.max_points, cfgs.gt_zero_on_collision)
    print(f'[{lab}] {info["n_scenes"]} scenes, {info["n_total"]:,} pts total, using {len(mu):,} valid pts')
    results[lab] = {'info': info, 'subsets': {}}
    for sname, key in SUBSETS:
        m = np.ones(len(mu), bool) if key is None else (gt == 0 if key == 'zero' else gt > 0)
        if m.sum() < 100:
            continue
        curves, spm = sparsification(mu[m], var[m], gt[m], cfgs.n_random)
        cv = coverage(mu[m], var[m], gt[m], cfgs.levels)
        # 불확실성과 실제 오차의 순위 상관 (서브샘플로 계산)
        sub = np.random.default_rng(0).choice(int(m.sum()), min(int(m.sum()), 2_000_000), replace=False)
        rho = stats.spearmanr(var[m][sub], np.abs(mu[m] - gt[m])[sub]).correlation
        results[lab]['subsets'][sname] = {'curves': curves, 'spars': spm, 'cov': cv, 'spearman': float(rho)}
        for k in ('uncertainty', 'random', 'oracle'):
            for f, y in zip(FRACS, curves[k]):
                sp_rows.append({'split': lab, 'subset': sname, 'method': k, 'frac_removed': f, 'rmse': y})
        for p, c, w in zip(cv['grid'], cv['coverage'], cv['width']):
            cov_rows.append({'split': lab, 'subset': sname, 'nominal': p, 'observed': c, 'mean_width': w})

pd.DataFrame(sp_rows).to_csv(os.path.join(cfgs.out_dir, 'sparsification.csv'), index=False, float_format='%.6g')
pd.DataFrame(cov_rows).to_csv(os.path.join(cfgs.out_dir, 'coverage.csv'), index=False, float_format='%.6g')

# ---------------------------------------------------------------- text summary
L = []
L.append('불확실성 = aleatoric + epistemic (원래 NIG 값, /100 해서 score 단위 분산)')
L.append('예측구간 = 가우시안 근사 mu ± z * sigma (Student-t 자유도 미사용)')
L.append('GT = ' + ('seal * wrench, GT collision 이면 0 (--gt_zero_on_collision)' if cfgs.gt_zero_on_collision else 'seal * wrench (학습 target, collision 미반영)'))
L.append('')
for lab in labels:
    info = results[lab]['info']
    L.append(f'################ {lab}  ({info["n_scenes"]} scenes, {info["n_total"]:,} pts, '
             f'sample rate {info["keep_p"]:.3f})')
    L.append('① Sparsification (RMSE, score 단위)')
    L.append(f"{'subset':<6} {'N':>12} {'RMSE':>7} | {'AUSE':>7} {'AURG':>7} | {'AUSE/R0':>7} {'AURG/R0':>7} | "
             f"{'rm30% unc':>9} {'random':>7} {'oracle':>7} | {'spearman':>8}")
    for sname, r in results[lab]['subsets'].items():
        s = r['spars']; q = s['rmse@remove30%']
        L.append(f"{sname:<6} {s['n']:>12,} {s['rmse_full']:>7.4f} | {s['AUSE']:>7.4f} {s['AURG']:>7.4f} | "
                 f"{s['AUSE_norm']:>7.3f} {s['AURG_norm']:>7.3f} | {q['uncertainty']:>9.4f} {q['random']:>7.4f} "
                 f"{q['oracle']:>7.4f} | {r['spearman']:>8.3f}")
    L.append('  AURG > 0 : 불확실성 기반 제거가 random 보다 RMSE 를 더 줄임 / AUSE 가 0 에 가까울수록 oracle 에 가까움')
    L.append('  spearman : 불확실성과 |오차| 의 순위 상관')
    L.append('② Coverage (가우시안 근사): 명목 수준별 실제 포함률  [w = 평균 구간 폭, score 단위]')
    L.append('  |cov-p| mean = 5%~95% (5% 간격) 전체에서 |실제 - 명목| 평균')
    hdr = f"{'subset':<6} " + ' '.join(f"{'nominal ' + str(int(p * 100)) + '%':<19}" for p in cfgs.levels) + f" {'|cov-p| mean':>12} {'sigma med':>9}"
    L.append(hdr)
    for sname, r in results[lab]['subsets'].items():
        cv = r['cov']
        cells = []
        for p in cfgs.levels:
            i = int(np.argmin(np.abs(cv['grid'] - p)))
            cells.append(f"{cv['coverage'][i] * 100:5.1f}% [w {cv['width'][i]:.3f}]  ")
        L.append(f"{sname:<6} " + ' '.join(cells) + f" {cv['cal_err']:>12.4f} {cv['sigma_median']:>9.4f}")
    L.append('  실제 > 명목 : 구간이 너무 넓음 (under-confident) / 실제 < 명목 : 구간이 너무 좁음 (over-confident)')
    L.append('')
text = '\n'.join(L)
print(text)
with open(os.path.join(cfgs.out_dir, 'summary_uncertainty.txt'), 'w') as fp:
    fp.write(text + '\n')
with open(os.path.join(cfgs.out_dir, 'summary_uncertainty.json'), 'w') as fp:
    json.dump({lab: {'info': results[lab]['info'],
                     'subsets': {s: {'sparsification': r['spars'], 'spearman': r['spearman'],
                                     'coverage': {'nominal': r['cov']['grid'].tolist(),
                                                  'observed': r['cov']['coverage'].tolist(),
                                                  'mean_width': r['cov']['width'].tolist(),
                                                  'cal_err': r['cov']['cal_err']}}
                                 for s, r in results[lab]['subsets'].items()}}
               for lab in labels}, fp, indent=2)

# ---------------------------------------------------------------- figures
subset_names = [s for s, _ in SUBSETS]

# fig_u1: split 별 sparsification
for lab in labels:
    subs = results[lab]['subsets']
    fig, axes = plt.subplots(1, len(subs), figsize=(5.2 * len(subs), 4.4), squeeze=False)
    for ax, (sname, r) in zip(axes[0], subs.items()):
        c = r['curves']
        x = FRACS * 100
        ax.fill_between(x, c['random_min'], c['random_max'], color=INK_3, alpha=0.2, lw=0)
        ax.plot(x, c['random'], color=INK_3, lw=1.8, label='random')
        ax.plot(x, c['oracle'], color=INK, lw=1.6, ls='--', label='oracle (true error)')
        ax.plot(x, c['uncertainty'], color=C_UNC, lw=2.2, label='total uncertainty')
        s = r['spars']
        ax.set_title(f"{sname}  (n={s['n']:,})\nAUSE={s['AUSE']:.4f}  AURG={s['AURG']:.4f}  ρ={r['spearman']:.3f}")
        ax.set_xlabel('% of points removed (highest first)')
        ax.set_ylabel('RMSE of remaining (score units)')
        ax.set_ylim(bottom=0)
    axes[0][0].legend(loc='lower left')
    fig.suptitle(f'Sparsification — {lab}', x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(cfgs.out_dir, f'fig_u1_sparsification_{lab}.png'), dpi=150)
    plt.close(fig)

# fig_u1 compare: split 간 (정규화 RMSE)
fig, axes = plt.subplots(1, len(subset_names), figsize=(5.2 * len(subset_names), 4.4), squeeze=False)
for ax, sname in zip(axes[0], subset_names):
    for i, lab in enumerate(labels):
        r = results[lab]['subsets'].get(sname)
        if r is None:
            continue
        col, ls = split_style(i)
        c = r['curves']; base = c['uncertainty'][0]
        ax.plot(FRACS * 100, c['uncertainty'] / base, color=col, ls=ls, lw=2, label=f'{lab} — uncertainty')
        ax.plot(FRACS * 100, c['oracle'] / base, color=col, ls=':', lw=1.2, alpha=0.8)
    ax.axhline(1.0, color=INK_3, lw=1.5, label='random (expected)')
    ax.set_title(f'{sname}  (dotted = oracle)')
    ax.set_xlabel('% of points removed (highest first)')
    ax.set_ylabel('RMSE / RMSE at 0% removed')
    ax.set_ylim(bottom=0)
axes[0][0].legend(loc='lower left')
fig.suptitle('Sparsification — split comparison (normalized)', x=0.01, ha='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(cfgs.out_dir, 'fig_u1_sparsification_compare.png'), dpi=150)
plt.close(fig)

# fig_u2: coverage calibration + 구간 폭
fig, axes = plt.subplots(2, len(subset_names), figsize=(5.2 * len(subset_names), 9), squeeze=False)
for j, sname in enumerate(subset_names):
    ax, axw = axes[0][j], axes[1][j]
    ax.plot([0, 1], [0, 1], color=INK_3, lw=1.5, ls='--', label='ideal')
    for i, lab in enumerate(labels):
        r = results[lab]['subsets'].get(sname)
        if r is None:
            continue
        col, ls = split_style(i)
        cv = r['cov']
        ax.plot(cv['grid'], cv['coverage'], color=col, ls=ls, lw=2, marker='o', ms=4, label=f"{lab} (|cov−p|={cv['cal_err']:.3f})")
        axw.plot(cv['grid'], cv['width'], color=col, ls=ls, lw=2, marker='o', ms=4, label=lab)
    for p in cfgs.levels:
        ax.axvline(p, color=GRID, lw=1, zorder=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_title(f'{sname}: nominal vs observed coverage')
    ax.set_xlabel('nominal coverage p  (interval μ ± z·σ)')
    ax.set_ylabel('observed fraction of GT inside')
    ax.text(0.97, 0.05, 'above diagonal → too wide\nbelow diagonal → too narrow', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=8, color=INK_2)
    ax.legend(loc='upper left', fontsize=8)
    axw.set_title(f'{sname}: mean interval width')
    axw.set_xlabel('nominal coverage p')
    axw.set_ylabel('mean width (score units)')
    axw.legend(loc='upper left', fontsize=8)
fig.suptitle('Coverage calibration — Gaussian approx. (σ² = (aleatoric + epistemic) / 100, no Student-t df)',
             x=0.01, ha='left', fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(cfgs.out_dir, 'fig_u2_coverage.png'), dpi=150)
plt.close(fig)

# fig_u3: 표준화 잔차 분포
fig, axes = plt.subplots(1, len(subset_names), figsize=(5.2 * len(subset_names), 4.4), squeeze=False)
zb = np.linspace(-6, 6, 121)
for ax, sname in zip(axes[0], subset_names):
    for i, lab in enumerate(labels):
        r = results[lab]['subsets'].get(sname)
        if r is None:
            continue
        col, ls = split_style(i)
        z = np.clip(r['cov']['z_signed'], zb[0], zb[-1])
        ax.hist(z, bins=zb, density=True, histtype='step', color=col, ls=ls, lw=1.8,
                label=f"{lab} (mean {np.mean(r['cov']['z_signed']):+.2f}, std {np.std(r['cov']['z_signed']):.2f})")
    ax.plot(zb, stats.norm.pdf(zb), color=INK, lw=1.4, ls='--', label='N(0, 1)')
    ax.set_title(f'{sname}: (GT − μ) / σ')
    ax.set_xlabel('standardized residual (clipped to ±6)')
    ax.set_ylabel('density')
    ax.legend(loc='upper left', fontsize=8)
fig.suptitle('Standardized residuals — narrower than N(0,1) → σ too large; wider → σ too small; shifted → bias',
             x=0.01, ha='left', fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(cfgs.out_dir, 'fig_u3_standardized_residual.png'), dpi=150)
plt.close(fig)

print(f'\nsaved to {cfgs.out_dir}')
