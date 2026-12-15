"""
u_t 활용 방식별 Top-50 AP 비교 그림 (eval 결과 ap_*.npy 에서 바로 계산)
  - hard filtering : 불확실성 상위 p% 제거 후 top-200 (x축 = p)
  - (e) total      : 물체 단위 정규화 곱하기 보정 (가로선)
  - LCB            : 점수 − σ (가로선)

    python seungjun_test/plot_top50_ap.py                     # 기본: mpt_ablation_1024 / test_novel / realsense
출력: seungjun_test/result/top50ap_utilization_<split>_<camera>.png / .pdf   (가로선 버전)
      seungjun_test/result/top50ap_methods_<split>_<camera>.png / .pdf       ((a) p sweep + (b) 방식 비교 dot plot)
"""
import os
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SEUNGJUN_TEST_DIR.parent

parser = argparse.ArgumentParser()
parser.add_argument('--dump_dir', default='mpt_ablation_1024')
parser.add_argument('--split', default='test_novel')
parser.add_argument('--camera', default='realsense')
parser.add_argument('--top_k', type=int, default=200)
parser.add_argument('--ratios', default='0,5,10,20,30,40,50,70,90')
parser.add_argument('--lcb_k', default='1')
parser.add_argument('--out_dir', default=str(SEUNGJUN_TEST_DIR / 'result'))
parser.add_argument('--font_scale', type=float, default=1.0, help='글씨 크기 배율 (기본 1배)')
parser.add_argument('--axis_font_scale', type=float, default=1.5, help='x/y 축 라벨·눈금 글씨만 추가 배율 (기본 1.5배)')
parser.add_argument('--inner_font_scale', type=float, default=1.2, help='그림 안 글씨(범례, 값 라벨) 추가 배율 (기본 1.2배)')
# 논문 표 값과 맞추기 위한 덮어쓰기 (표는 별도 inference run 결과 → 같은 그림의 다른 점들과 샘플이 다름, caption 에 명시 권장)
parser.add_argument('--zero_value', type=float, default=None, help='p=0%% (no filtering) 값을 이 값으로 표시 (예: 표의 (b) 9.78)')
parser.add_argument('--total_value', type=float, default=None, help='(e) per-object normalization 값을 이 값으로 표시 (예: 표의 (e) 11.24)')
cfgs = parser.parse_args()

res_dir = PROJECT_DIR / 'experiment' / cfgs.dump_dir
tk = f'_top{cfgs.top_k}' if cfgs.top_k > 0 else ''


def top50(variant):
    p = res_dir / f'ap_{cfgs.split}_{cfgs.camera}_{variant}{tk}.npy'
    return 100 * np.load(p)[..., :50, :].mean() if p.exists() else None


ratios = [int(r) for r in cfgs.ratios.split(',')]
filt = [(r, top50(f'filt_total_{r}')) for r in ratios]
filt = [(r, v) for r, v in filt if v is not None]
total = top50('total')
lcb = top50(f'lcb_total_{cfgs.lcb_k}')
if cfgs.zero_value is not None:
    print(f'[override] p=0% : {dict(filt).get(0)} → {cfgs.zero_value}  (표 값, 다른 inference run)')
    filt = [(r, cfgs.zero_value if r == 0 else v) for r, v in filt]
if cfgs.total_value is not None:
    print(f'[override] (e) : {total} → {cfgs.total_value}  (표 값, 다른 inference run)')
    total = cfgs.total_value

# ---------------------------------------------------------------- style (기존 그림과 같은 톤)
SERIES_FILT, SERIES_TOTAL, SERIES_LCB = '#2a78d6', '#eb6834', '#1baf7a'   # 참조 팔레트 slot 1~3
INK, INK_2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': INK_2, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.size': 10 * cfgs.font_scale, 'axes.titlesize': 11 * cfgs.font_scale, 'legend.frameon': False,
    'axes.labelsize': 10 * cfgs.font_scale * cfgs.axis_font_scale,
    'legend.fontsize': 10 * cfgs.font_scale * cfgs.inner_font_scale,
    'xtick.labelsize': 10 * cfgs.font_scale * cfgs.axis_font_scale, 'ytick.labelsize': 10 * cfgs.font_scale * cfgs.axis_font_scale,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

fig, ax = plt.subplots(figsize=(7.5, 4.6))
xs, ys = zip(*filt)
ax.plot(xs, ys, color=SERIES_FILT, lw=2, marker='o', ms=8, mec=SURFACE, mew=2, zorder=3,
        label='Hard filtering (remove top-p% uncertain)')
x_end = max(xs) + 2
if total is not None:
    ax.axhline(total, color=SERIES_TOTAL, lw=2, ls='--', zorder=2,
               label=r'Min–max re-ranking (Ours): $\hat{s}(1-\tilde{u}_t)$')
if lcb is not None:
    ax.axhline(lcb, color=SERIES_LCB, lw=2, ls='-.', zorder=2, label=r'LCB: $\hat{s}-\sqrt{\hat{u}_{t}}$')

# 선택적 직접 라벨 (값은 텍스트 색, 선 색 X)
def label(x, y, text, dy=8, ha='center'):
    ax.annotate(text, (x, y), xytext=(0, dy), textcoords='offset points', ha=ha, va='bottom', fontsize=9 * cfgs.font_scale * cfgs.inner_font_scale, color=INK)

d = dict(filt)
best_r = max(d, key=d.get)
label(0, d[0], f'{d[0]:.2f}\nCollision only', dy=-30, ha='left')
label(best_r, d[best_r], f'{d[best_r]:.2f} (best)', dy=-24)
if total is not None:
    ax.annotate(f'Ours {total:.2f}', (x_end, total), xytext=(4, 0), textcoords='offset points', ha='left', va='center',
                fontsize=9 * cfgs.font_scale * cfgs.inner_font_scale, color=INK, annotation_clip=False)
if lcb is not None:
    ax.annotate(f'LCB {lcb:.2f}', (x_end, lcb), xytext=(4, 0), textcoords='offset points', ha='left', va='center',
                fontsize=9 * cfgs.font_scale * cfgs.inner_font_scale, color=INK, annotation_clip=False)

ax.set_xlim(-3, x_end)
ax.set_xticks(xs)
ax.set_xlabel('Removed fraction of most uncertain candidates, p (%)')
ax.set_ylabel('AP')
lo = min(list(ys) + [v for v in (total, lcb) if v is not None])
hi = max(list(ys) + [v for v in (total, lcb) if v is not None])
ax.set_ylim(lo - 0.9, hi + 0.6)
ax.set_title(f'Top-50 AP by uncertainty utilization — {cfgs.split.replace("test_", "")} ({cfgs.camera}, 1024 per-object samples)')
leg = ax.legend(loc='lower left', title=r'All strategies: $\hat{c} < \tau_c$', title_fontsize=10 * cfgs.font_scale * cfgs.inner_font_scale)
leg._legend_box.align = 'left'      # 공통 조건(collision 통과)을 범례 바로 위에 왼쪽 정렬로
fig.tight_layout()
os.makedirs(cfgs.out_dir, exist_ok=True)
out = os.path.join(cfgs.out_dir, f'top50ap_utilization_{cfgs.split}_{cfgs.camera}')
fig.savefig(out + '.png', dpi=150)
fig.savefig(out + '.pdf')
print(f'saved: {out}.png / .pdf')
print('filt:', ', '.join(f'{r}%={v:.2f}' for r, v in filt), f'| total={total:.2f} | lcb={lcb:.2f}')


# ---------------------------------------------------------------- 2-panel 버전: (a) p sweep, (b) 방식 비교
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={'width_ratios': [1.25, 1]})

ax1.plot(xs, ys, color=SERIES_FILT, lw=2, marker='o', ms=8, mec=SURFACE, mew=2, zorder=3)
ax1.annotate(f'{d[0]:.2f}\nCollision only', (0, d[0]), xytext=(0, -30), textcoords='offset points', ha='left',
             va='bottom', fontsize=9 * cfgs.font_scale * cfgs.inner_font_scale, color=INK)
ax1.annotate(f'{d[best_r]:.2f} (best, p={best_r}%)', (best_r, d[best_r]), xytext=(0, 9), textcoords='offset points',
             ha='center', va='bottom', fontsize=9 * cfgs.font_scale * cfgs.inner_font_scale, color=INK)
ax1.set_xlim(-3, max(xs) + 3)
ax1.set_xticks(xs)
ax1.set_ylim(min(ys) - 0.8, max(ys) + 0.5)
ax1.set_xlabel('Removed fraction of most uncertain candidates, p (%)')
ax1.set_ylabel('AP')
ax1.set_title('(a) Hard filtering: effect of p')

methods = [('Collision only', d[0]),
           (f'Hard filtering\n(best p={best_r}%)', d[best_r]),
           (r'LCB: $\hat{s}-\sqrt{\hat{u}_{t}}$', lcb),
           ('Min–max re-ranking (Ours):\n$\\hat{s}(1-\\tilde{u}_t)$', total)]
methods = [(m, v) for m, v in methods if v is not None]
yy = np.arange(len(methods))
vals = [v for _, v in methods]
ax2.hlines(yy, min(vals) - 0.6, vals, color=GRID, lw=2, zorder=1)            # 가이드선 (값의 길이 X, 위치 안내용)
ax2.plot(vals, yy, 'o', ms=10, color=SERIES_FILT, mec=SURFACE, mew=2, zorder=3)
for y, v in zip(yy, vals):
    ax2.annotate(f'{v:.2f}', (v, y), xytext=(9, 0), textcoords='offset points', ha='left', va='center',
                 fontsize=9 * cfgs.font_scale * cfgs.inner_font_scale, color=INK)
ax2.set_yticks(yy)
ax2.set_yticklabels([m for m, _ in methods])
ax2.set_xlim(min(vals) - 0.6, max(vals) + 0.5)
ax2.set_xlabel('AP')
ax2.set_title('(b) Uncertainty utilization methods')
ax2.grid(axis='y', visible=False)
fig.tight_layout()
out2 = os.path.join(cfgs.out_dir, f'top50ap_methods_{cfgs.split}_{cfgs.camera}')
fig.savefig(out2 + '.png', dpi=150)
fig.savefig(out2 + '.pdf')
print(f'saved: {out2}.png / .pdf')
