"""
이미 추론해 둔 raw 결과 (inference_mpt_correct_all_points.py --save_raw) 로
seungjun_analyze_score_range.py 의 fig1(점수 분포) / fig3(범위 밖 정도) 를 그리는 스크립트 (모델 추론 / eval 없음)

  pred score = gamma / 10                         ← raw 의 gamma
  GT score   = gt_seal * gt_wrench                ← seungjun_collect_score_range.py 의 compute_gt_scores 와 같은 방식
                                                     (pick point 를 픽셀로 역투영 → seal label, GT pose 로 wrench 계산, CPU만 사용)

출력 (기본: seungjun_test/result/)
  (그림은 .png 와 벡터 .pdf 둘 다 저장)
  fig1_histogram_<split>_<camera>.png          : 점수 분포 (log y), pred 막대 + GT 점선
  fig3_outside_magnitude_<split>_<camera>.png  : (왼쪽) 음수 예측 크기 분포, (오른쪽) 허용오차(eps)별 범위 밖 비율
  fig3b_tolerance_<split>_<camera>.png         : 위 오른쪽 곡선만 (fig1 = (a), 이 그림 = (b) 구성용)
  fig1_data_<split>_<camera>.npz               : 그림 다시 그릴 때용 요약 데이터 (--replot)

사용 예:
  python seungjun_test/seungjun_fig1_from_raw.py --split test_seen
  python seungjun_test/seungjun_fig1_from_raw.py --split test_seen --replot      # 계산 없이 그림만 다시
  python seungjun_test/seungjun_fig1_from_raw.py --split all                     # seen + similar + novel 합쳐서
"""
import os
import sys
import argparse
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SEUNGJUN_TEST_DIR.parent          # MPT_0402_2head_DWAloss
sys.path.insert(0, str(PROJECT_DIR))

parser = argparse.ArgumentParser()
parser.add_argument('--dump_dir', default='mpt_ablation_allpoints', help='experiment/ 아래 raw 결과 폴더')
parser.add_argument('--split', default='test_seen', help='test_seen | test_similar | test_novel | all (= seen+similar+novel)')
parser.add_argument('--camera', default='realsense')
parser.add_argument('--anno_stride', type=int, default=8, help='annotation 간격 (8 = 씬당 32장, collect 스크립트 기본값과 동일)')
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet')
parser.add_argument('--out_dir', default=str(SEUNGJUN_TEST_DIR / 'result'))
parser.add_argument('--bins', type=int, default=200)
parser.add_argument('--num_workers', type=int, default=4)
parser.add_argument('--fig1_legend_fs', type=float, default=15, help='fig1 범례 글씨 크기 (기본 15pt)')
parser.add_argument('--fig1_headroom', type=float, default=3e2, help='fig1 y축 위쪽 여백 배율 (범례 자리)')
parser.add_argument('--replot', action='store_true', help='저장된 fig1_data 로 그림만 다시 그림')
cfgs = parser.parse_args()
os.makedirs(cfgs.out_dir, exist_ok=True)
# all points 결과는 기존 이름 그대로, 그 외(예: mpt_ablation_1024)는 이름에 접미사 (_1024) → 덮어쓰지 않게
tag = f'{cfgs.split}_{cfgs.camera}' + ('' if cfgs.dump_dir == 'mpt_ablation_allpoints' else '_' + cfgs.dump_dir.replace('mpt_ablation_', ''))
data_path = os.path.join(cfgs.out_dir, f'fig1_data_{tag}.npz')
fig_path = os.path.join(cfgs.out_dir, f'fig1_histogram_{tag}.png')
fig3_path = os.path.join(cfgs.out_dir, f'fig3_outside_magnitude_{tag}.png')
SPLIT_SCENES = {'test_seen': range(100, 130), 'test_similar': range(130, 160), 'test_novel': range(160, 190),
                'all': range(100, 190)}
SPLIT_LABEL = {'all': 'seen + similar + novel'}


def split_of(scene_idx):
    """raw 결과 폴더 이름 (씬 번호 → split)"""
    return 'test_seen' if scene_idx < 130 else 'test_similar' if scene_idx < 160 else 'test_novel'

# ---------------------------------------------------------------- GT (seungjun_collect_score_range.py 와 동일)
ds = None


def compute_gt_scores(ds, scene_idx, anno_idx, pick_points, pick_normals):
    import cv2
    import scipy.io as scio
    from model_utils.data_loader_suctionnet import batch_get_wrench_score, transform_point_cloud
    from model_utils.loader_utils import CameraInfo, create_point_cloud_from_depth_image, get_workspace_mask
    index = ds.sceneIds.index(f'scene_{int(scene_idx):04d}') * 256 + anno_idx
    depth = cv2.imread(ds.depthpath[index], cv2.IMREAD_UNCHANGED).astype(np.float32)
    seg = cv2.imread(ds.labelpath[index], cv2.IMREAD_UNCHANGED).astype(np.float32)
    meta = scio.loadmat(ds.metapath[index])
    obj_idxs = meta['cls_indexes'].flatten().astype(np.int32)
    poses = meta['poses']
    intrinsic = meta['intrinsic_matrix']
    camera = CameraInfo(1280.0, 720.0, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2],
                        meta['factor_depth'])
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
    H, W = depth.shape

    scene = ds.scenename[index]
    camera_poses = np.load(os.path.join(ds.root, 'scenes', scene, ds.camera, 'camera_poses.npy'))
    align_mat = np.load(os.path.join(ds.root, 'scenes', scene, ds.camera, 'cam0_wrt_table.npy'))
    camera_pose = np.dot(align_mat, camera_poses[ds.frameid[index]])
    # 현재 data loader 의 test_inference 와 같은 outlier=0.02 (label 이 이 mask 기준으로 저장되어 있음)
    # ※ collect 스크립트는 ds.outlier(현재 0.05)를 써서 지금 loader 에서는 label 길이가 안 맞음
    mask = (depth > 0) & get_workspace_mask(cloud, seg, trans=camera_pose, outlier=0.02)

    seal_all = np.load(ds.suctionnesspath[index])['seal_score'][:, 0]
    if len(seal_all) != mask.sum():
        raise RuntimeError(f"seal_score length {len(seal_all)} != mask size {mask.sum()} (scene {scene_idx}, anno {anno_idx})")
    pix2idx = np.full(H * W, -1, dtype=np.int64)
    pix2idx[np.flatnonzero(mask)] = np.arange(mask.sum())

    pts = pick_points.reshape(-1, 3).astype(np.float64)
    nrm = pick_normals.reshape(-1, 3).astype(np.float64)
    z = pts[:, 2]
    u = np.rint(pts[:, 0] * camera.fx / z + camera.cx).astype(np.int64)
    v = np.rint(pts[:, 1] * camera.fy / z + camera.cy).astype(np.int64)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v = np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)
    factor_depth = float(np.asarray(meta['factor_depth']).ravel()[0])
    ok = inside & (np.abs(depth[v, u] / factor_depth - z) < 1e-3)
    idx = np.where(ok, pix2idx[v * W + u], -1)

    gt_seal = np.full(len(pts), np.nan, dtype=np.float32)
    gt_seal[idx >= 0] = seal_all[idx[idx >= 0]]

    g_direction = np.array([[0, 0, -1]], dtype=np.float32)
    g_direction = transform_point_cloud(g_direction, np.linalg.inv(camera_pose), '4x4')
    g_direction = g_direction / np.linalg.norm(g_direction)
    gt_obj = np.where(ok, seg[v, u], 0).astype(np.int32)
    gt_wrench = np.full(len(pts), np.nan, dtype=np.float32)
    for obj in np.unique(gt_obj):
        pose_idx = np.flatnonzero(obj_idxs == obj)
        if obj == 0 or len(pose_idx) == 0:
            continue
        m = gt_obj == obj
        center = np.transpose(poses, (2, 0, 1))[pose_idx[0]][:3, 3]
        gt_wrench[m] = batch_get_wrench_score(pts[m], nrm[m], center, g_direction)
    return gt_seal, gt_wrench


def one_annotation(args):
    scene_idx, anno_idx = args
    raw = np.load(os.path.join(PROJECT_DIR, 'experiment', cfgs.dump_dir, split_of(scene_idx), f'scene_{scene_idx:04d}',
                               cfgs.camera, 'raw', f'{anno_idx:04d}.npz'))
    score = (raw['gamma'] / np.float32(10.0)).astype(np.float32)
    gt_seal, gt_wrench = compute_gt_scores(ds, scene_idx, anno_idx, raw['points'], raw['normals'])
    return score, (gt_seal * gt_wrench).astype(np.float32)


# ---------------------------------------------------------------- 계산
if not cfgs.replot:
    from tqdm import tqdm
    from model_utils.data_loader_suctionnet import PT_dataset
    ds = PT_dataset(cfgs.dataset_root, split='test' if cfgs.split == 'all' else cfgs.split, camera=cfgs.camera, use_color=False)
    tasks = [(s, a) for s in SPLIT_SCENES[cfgs.split] for a in range(0, 256, cfgs.anno_stride)]
    S_list, G_list = [], []
    with Pool(cfgs.num_workers) as p:
        for s, g in tqdm(p.imap(one_annotation, tasks, chunksize=2), total=len(tasks), desc=f'{tag} GT'):
            S_list.append(s)
            G_list.append(g)
    S = np.concatenate(S_list)
    G = np.concatenate(G_list)
    del S_list, G_list
    GV = np.isfinite(G)

    bw = 1.0 / cfgs.bins
    lo = np.floor(min(S.min(), -0.05) / bw) * bw
    hi = np.ceil(max(S.max(), 1.05) / bw) * bw
    bins = np.arange(lo, hi + bw / 2, bw)
    rng = np.random.default_rng(0)

    # fig3 용: [0,1] 밖으로 벗어난 거리 (analyze 스크립트와 동일한 log bin) + 허용오차별 범위 밖 비율
    dist_below = np.sort(-S[S < 0])          # s < 0  → 거리 = -s
    dist_above = np.sort(S[S > 1] - 1)       # s > 1  → 거리 = s - 1
    all_d = np.concatenate([dist_below, dist_above])
    if all_d.size > 0:
        dlo = max(all_d[all_d > 0].min() if (all_d > 0).any() else 1e-8, 1e-8)
        dhi = max(all_d.max(), 1e-6)
        lbins = np.logspace(np.log10(dlo), np.log10(dhi) + 1e-9, 60)
    else:
        lbins = np.logspace(-8, -6, 60)
    eps_grid = np.logspace(-7, 0, 120)
    # s < -eps ⟺ 거리 > eps,  s > 1+eps ⟺ 거리 > eps
    below_frac = (dist_below.size - np.searchsorted(dist_below, eps_grid, side='right')) / S.size * 100
    above_frac = (dist_above.size - np.searchsorted(dist_above, eps_grid, side='right')) / S.size * 100
    del all_d

    # 음수 예측 중 ŝ < −ε 인 점들에서 GT = 0 비율 (GT 계산 가능한 점 기준), 점이 100개 미만이면 NaN
    neg = S < 0
    d_neg, g_neg = -S[neg], G[neg]
    order = np.argsort(d_neg)
    d_sorted = d_neg[order]
    v_sorted = np.isfinite(g_neg[order])
    z_sorted = v_sorted & (g_neg[order] == 0)
    suffix = lambda m: np.concatenate([np.cumsum(m[::-1])[::-1], [0]])
    idx = np.searchsorted(d_sorted, eps_grid, side='right')          # d > ε 인 점들 = idx 이후
    cnt_valid, cnt_zero = suffix(v_sorted)[idx], suffix(z_sorted)[idx]
    gt0_pct_neg = np.where(cnt_valid >= 100, 100 * cnt_zero / np.maximum(cnt_valid, 1), np.nan)
    gt0_cum_neg = 100 * cnt_zero / max(int(neg.sum()), 1)          # 분모 = 전체 음수 예측 (주황 곡선과 같은 분모)
    gtpos_cum_neg = 100 * (cnt_valid - cnt_zero) / max(int(neg.sum()), 1)               # GT > 0
    gtnan_cum_neg = 100 * suffix(~v_sorted)[idx] / max(int(neg.sum()), 1)               # GT 계산 불가 (배경, NaN)
    del d_neg, g_neg, order, d_sorted, v_sorted, z_sorted

    np.savez(data_path, gt0_pct_neg=gt0_pct_neg, gt0_cum_neg=gt0_cum_neg, gtpos_cum_neg=gtpos_cum_neg, gtnan_cum_neg=gtnan_cum_neg,
             lbins=lbins, hist_below=np.histogram(dist_below, bins=lbins)[0], hist_above=np.histogram(dist_above, bins=lbins)[0],
             eps_grid=eps_grid, below_frac=below_frac, above_frac=above_frac,
             bins=bins,
             pred_hist=np.histogram(S, bins=bins)[0],
             gt_hist=np.histogram(G[GV], bins=bins)[0],
             pred_sub=S[rng.choice(S.size, min(S.size, 50_000), replace=False)],   # KDE 용 (analyze 스크립트와 동일하게 5만 개)
             mean=S.mean(dtype=np.float64), std=S.std(dtype=np.float64),
             below=int((S < 0).sum()), above=int((S > 1).sum()), n=S.size,
             gt_zero=int((G[GV] == 0).sum()), n_gt=int(GV.sum()),
             n_scenes=len(SPLIT_SCENES[cfgs.split]), n_annos=len(tasks))
    print(f'saved data: {data_path}')

# ---------------------------------------------------------------- 그림 (seungjun_analyze_score_range.py 와 같은 스타일)
C_BELOW, C_IN, C_ABOVE = '#eb6834', '#2a78d6', '#1baf7a'
INK, INK_2, INK_3, GRID = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df'
plt.rcParams.update({
    'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb',
    'axes.edgecolor': INK_2, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'font.size': 10, 'axes.titlesize': 11, 'legend.frameon': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,   # PDF 에 TrueType 글꼴 임베드 (논문 제출 시스템 호환)
})
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

d = np.load(data_path)
if 'lbins' not in d.files:
    raise SystemExit(f'{data_path} 는 fig3 데이터가 없는 예전 파일입니다 → --replot 없이 다시 실행하세요')
bins, n = d['bins'], int(d['n'])
below, above = int(d['below']), int(d['above'])
r = {'n': n, 'below_0': below, 'in_0_1': n - below - above, 'above_1': above,
     'below_0_%': 100 * below / n, 'in_0_1_%': 100 * (n - below - above) / n, 'above_1_%': 100 * above / n}
gt_zero_pct = 100 * int(d['gt_zero']) / max(int(d['n_gt']), 1)
title_info = (f"N={n:,} pick points, {int(d['n_scenes'])} scenes, {int(d['n_annos'])} annotations — "
              f"{SPLIT_LABEL.get(cfgs.split, cfgs.split)} / {cfgs.camera}")

# fig1: 점수 분포 (log y) — pred 막대 + GT 점선 + KDE
widths = np.diff(bins)
pred_density = d['pred_hist'] / (d['pred_hist'].sum() * widths)
gt_density = d['gt_hist'] / (max(d['gt_hist'].sum(), 1) * widths)
centers = 0.5 * (bins[:-1] + bins[1:])
colors = np.where(centers < 0, C_BELOW, np.where(centers > 1, C_ABOVE, C_IN))

FIG1_FONT = {'font.size': 15, 'axes.titlesize': 16.5, 'legend.fontsize': cfgs.fig1_legend_fs,   # 기존(10/11)의 1.5배
             'xtick.labelsize': 15, 'ytick.labelsize': 15, 'axes.labelsize': 15}
with plt.rc_context(FIG1_FONT):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    # 막대 240개 + 흰 테두리 대신 '채운 계단(stairs)' 하나로 그림
    #   → PDF 를 축소해도 흰 테두리가 파란 막대를 덮지 않음 (테두리 없는 단일 도형, 벡터 유지)
    # 그리는 순서 (zorder): 기준선(0,1) < [0,1] 영역 < GT 점선 < 범위 밖 영역(<0, >1, 0 바로 왼쪽 주황이 안 가려지게)
    floor = 1e-6                                   # log 축 바닥 (ylim 1e-4 보다 아래라 안 보임)
    inside = (centers >= 0) & (centers <= 1)
    ax.stairs(np.where(inside, np.maximum(pred_density, floor), floor), bins, baseline=floor, fill=True,
              color=C_IN, lw=0, zorder=2)
    for m, c in [(centers < 0, C_BELOW), (centers > 1, C_ABOVE)]:
        if (m & (pred_density > 0)).any():
            ax.stairs(np.where(m, np.maximum(pred_density, floor), floor), bins, baseline=floor, fill=True,
                      color=c, lw=0, zorder=5)
    ax.set_yscale('log')
    for x in (0, 1):
        ax.axvline(x, color=INK_2, lw=1, ls='--', zorder=1)
    ax.stairs(gt_density, bins, color=INK, lw=1.8, ls=(0, (4, 2)), zorder=3)
    ax.set_ylim(bottom=1e-4, top=max(pred_density.max(), gt_density.max()) * cfgs.fig1_headroom)   # 위쪽에 범례 자리
    ax.set_yticks([1e-4, 1e-2, 1e0, 1e2])          # 범례 자리(10^2 위)에는 눈금 표시 안 함
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(bins[0], bins[-1])
    fig1_big = 15 * 1.5                      # fig3b 의 제목/x축 라벨과 같은 크기 (22.5pt)
    ax.set_xlabel('score', fontsize=fig1_big)
    ax.set_ylabel('density (log)', fontsize=fig1_big)
    ax.set_title('Score distribution — log y', fontsize=fig1_big)
    ax.legend(handles=[Patch(color=C_BELOW, label='pred < 0'), Patch(color=C_IN, label='pred in [0, 1]'),
                       Patch(color=C_ABOVE, label='pred > 1'),
                       Line2D([], [], color=INK, lw=1.8, ls=(0, (4, 2)), label='GT (seal × wrench)')],
              loc='upper right', ncol=2, columnspacing=1.0, handlelength=1.6, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    fig.savefig(fig_path[:-4] + '.pdf')   # 벡터
    plt.close(fig)
print(f'saved figure: {fig_path} (+ .pdf)')

# fig3: (왼쪽) 음수 예측의 크기 분포, (오른쪽) 허용오차 eps 별 범위 밖 비율 — 논문용 정리
#   - 데이터 정보(N, scene, annotation)는 그림에 넣지 않고 caption 에 기재
#   - 오른쪽 비율의 분모 = 전체 예측 후보 수
lbins, hb, ha = d['lbins'], d['hist_below'], d['hist_above']
eps_grid, bf, af = d['eps_grid'], d['below_frac'], d['above_frac']
max_dev = float(lbins[-1])                                     # 실제 최대 이탈 크기 (log bin 상한)
eps_hi = max(10 ** np.ceil(np.log10(max_dev)), 2e-3)            # 최대 이탈이 들어가는 다음 10의 거듭제곱까지 (10^-3 표시 포함)
eps_marks = [1e-4, 1e-3]
fig3b_path = os.path.join(cfgs.out_dir, f'fig3b_tolerance_{tag}.png')


def draw_magnitude(ax):
    if hb.sum():
        ax.stairs(hb, lbins, fill=True, color=C_BELOW, alpha=0.85, label=r'pred $\hat{s} < 0$')
    if ha.sum():
        ax.stairs(ha, lbins, fill=True, color=C_ABOVE, alpha=0.85, label=r'pred $\hat{s} > 1$')
    ax.set_xscale('log')
    ax.legend(loc='upper left')
    ax.set_xlabel(r'Negative prediction magnitude, $-\hat{s}$' if not ha.sum() else r'Distance outside $[0, 1]$')
    ax.set_ylabel('Number of predictions')
    ax.set_title('Magnitude of negative predictions' if not ha.sum() else 'Magnitude of out-of-range predictions')


def draw_tolerance(ax, label_fs=9, denom='neg'):
    """denom='neg': y(ε) = 100 × #(ŝ < −ε) / #(ŝ < 0)  (음수 예측만 분모, 1 초과 예측은 없어서 제외)
       denom='all': y(ε) = 100 × #(ŝ < −ε) / 전체 후보 수"""
    neg = bf * n / max(below, 1) if denom == 'neg' else bf   # bf 는 전체 후보 대비 %
    ax.plot(eps_grid, neg, color=C_BELOW, lw=2)
    # 10^-4, 10^-3 위치의 실제 비율을 숫자로 표시
    for e in eps_marks:
        i = int(np.argmin(np.abs(np.log10(eps_grid) - np.log10(e))))
        v = neg[i]
        ax.plot([eps_grid[i]], [v], 'o', ms=6, color=INK, mec='white', mew=1.5, zorder=5, clip_on=False)
        ax.annotate(f'{v:.2g}%', (eps_grid[i], v), xytext=(0, 12), textcoords='offset points',
                    ha='center', va='bottom', fontsize=label_fs, color=INK)
    ax.set_xscale('log')
    ax.set_xlim(eps_grid[0], eps_hi)
    ax.set_ylim(bottom=0, top=105 if denom == 'neg' else neg.max() * 1.1)
    # 곡선은 그대로(양수 ε, log 축), 눈금 표기만 실제 점수 기준 음수(−ε)로
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, pos: r'$-10^{%d}$' % int(round(np.log10(v))) if v > 0 else ''))
    # x축 라벨 'score' 글씨만 현재 크기의 1.5배 (눈금 숫자는 그대로)
    from matplotlib.font_manager import FontProperties
    big_fs = FontProperties(size=matplotlib.rcParams['axes.labelsize']).get_size_in_points() * 1.5
    ax.set_xlabel('score', fontsize=big_fs)
    ax.set_ylabel(r'Negative predictions with $\hat{s} < -\epsilon$ (%)')
    ax.set_title('Negative-score violations', fontsize=big_fs)   # x축 라벨과 같은 크기


fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
draw_magnitude(axes[0])
draw_tolerance(axes[1])
fig.tight_layout()
fig.savefig(fig3_path, dpi=150)
fig.savefig(fig3_path[:-4] + '.pdf')   # 벡터
plt.close(fig)
print(f'saved figure: {fig3_path} (+ .pdf)')

# 오른쪽 곡선만 따로 (fig1 = (a), 이 그림 = (b) 로 쓰기 위해 fig1 과 같은 크기)
with plt.rc_context(FIG1_FONT):   # fig1 과 같이 글씨 1.5배
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    draw_tolerance(ax, label_fs=18)
    fig.tight_layout()
    fig.savefig(fig3b_path, dpi=150)
    fig.savefig(fig3b_path[:-4] + '.pdf')
    plt.close(fig)
print(f'saved figure: {fig3b_path} (+ .pdf)')

# fig3b_gt0: fig3b 곡선 + 그 안에서 GT = 0 인 부분을 누적 영역으로 (분모 = 전체 음수 예측, 주황 곡선과 동일), 새 파일
#   주황 선: ŝ < −ε 인 음수 예측 비율,  채운 영역: ŝ < −ε 이면서 GT = 0 인 비율  → 영역 위 틈 = GT > 0 (또는 GT 없음)
if 'gt0_cum_neg' in d.files:
    fig3b_gt0_path = os.path.join(cfgs.out_dir, f'fig3b_tolerance_gt0_{tag}.png')
    gcum = d['gt0_cum_neg']
    with plt.rc_context(FIG1_FONT):
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        # 아래부터 GT = 0 / GT > 0 / GT 없음(NaN) 을 쌓음 → 맨 위가 주황 곡선(전체 음수 예측)과 일치
        has3 = 'gtpos_cum_neg' in d.files
        layers = [(gcum, C_IN, 'GT = 0')]
        if has3:
            layers += [(d['gtpos_cum_neg'], '#1baf7a', 'GT > 0'), (d['gtnan_cum_neg'], '#8a8984', 'GT undefined (NaN)')]
        base = np.zeros_like(gcum)
        handles = [Line2D([], [], color=C_BELOW, lw=2, label=r'Negative predictions, $\hat{s}$')]
        from matplotlib.patches import Patch as _Patch
        for vals, col, lab in layers:
            ax.fill_between(eps_grid, base, base + vals, color=col, alpha=0.35, lw=0, zorder=1)
            base = base + vals
            handles.append(_Patch(facecolor=col, alpha=0.35, label=lab))
        draw_tolerance(ax, label_fs=18)
        ax.legend(handles=handles, loc='upper right', fontsize=16)
        ax.set_ylabel('Share of negative predictions (%)')
        fig.tight_layout()
        fig.savefig(fig3b_gt0_path, dpi=150)
        fig.savefig(fig3b_gt0_path[:-4] + '.pdf')
        plt.close(fig)
    i5 = int(np.argmin(np.abs(np.log10(eps_grid) + 5))); i4 = int(np.argmin(np.abs(np.log10(eps_grid) + 4)))
    tot = bf * n / max(below, 1)
    msg = []
    for nm, i in [('1e-7', 0), ('1e-5', i5), ('1e-4', i4)]:
        parts = f'전체 {tot[i]:.3g}% = GT0 {gcum[i]:.3g}%'
        if 'gtpos_cum_neg' in d.files:
            parts += f' + GT>0 {d["gtpos_cum_neg"][i]:.3g}% + NaN {d["gtnan_cum_neg"][i]:.3g}%'
        msg.append(f'ε={nm}: {parts}')
    print(f'saved figure: {fig3b_gt0_path} (+ .pdf) | ' + ' | '.join(msg))

# fig3b_gt0nan: GT = 0 과 NaN(GT 계산 불가) 을 하나로 묶은 버전 (2층: GT = 0 or NaN / GT > 0), 새 파일
if 'gtnan_cum_neg' in d.files:
    fig3b_gt0nan_path = os.path.join(cfgs.out_dir, f'fig3b_tolerance_gt0nan_{tag}.png')
    zero_or_nan = d['gt0_cum_neg'] + d['gtnan_cum_neg']
    with plt.rc_context(FIG1_FONT):
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        base = np.zeros_like(zero_or_nan)
        handles = [Line2D([], [], color=C_BELOW, lw=2, label=r'Negative predictions, $\hat{s}$')]
        from matplotlib.patches import Patch as _Patch
        for vals, col, lab in [(zero_or_nan, C_IN, 'GT = 0 or undefined (NaN)'), (d['gtpos_cum_neg'], '#1baf7a', 'GT > 0')]:
            ax.fill_between(eps_grid, base, base + vals, color=col, alpha=0.35, lw=0, zorder=1)
            base = base + vals
            handles.append(_Patch(facecolor=col, alpha=0.35, label=lab))
        draw_tolerance(ax, label_fs=18)
        ax.legend(handles=handles, loc='upper right', fontsize=16)
        ax.set_ylabel('Share of negative predictions (%)')
        fig.tight_layout()
        fig.savefig(fig3b_gt0nan_path, dpi=150)
        fig.savefig(fig3b_gt0nan_path[:-4] + '.pdf')
        plt.close(fig)
    i5 = int(np.argmin(np.abs(np.log10(eps_grid) + 5))); i4 = int(np.argmin(np.abs(np.log10(eps_grid) + 4)))
    tot = bf * n / max(below, 1)
    print(f'saved figure: {fig3b_gt0nan_path} (+ .pdf) | ' + ' | '.join(
        f'ε={nm}: 전체 {tot[i]:.3g}% = GT0+NaN {zero_or_nan[i]:.3g}% + GT>0 {d["gtpos_cum_neg"][i]:.3g}% '
        f'(음수 예측 중 GT0+NaN 비중 {100 * zero_or_nan[i] / max(tot[i], 1e-12):.1f}%)'
        for nm, i in [('1e-7', 0), ('1e-5', i5), ('1e-4', i4)]))

# fig3b_gt0nan_v2: 위 그림과 같은 구성, 분모만 전체 후보 (예전 fig3b 처럼 전체 dataset 대비 %), 새 파일
if 'gtnan_cum_neg' in d.files:
    v2_path = os.path.join(cfgs.out_dir, f'fig3b_tolerance_gt0nan_v2_{tag}.png')
    to_all = below / n                                    # 음수 예측 대비 % → 전체 후보 대비 %
    zero_or_nan_all = (d['gt0_cum_neg'] + d['gtnan_cum_neg']) * to_all
    pos_all = d['gtpos_cum_neg'] * to_all
    with plt.rc_context(FIG1_FONT):
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        base = np.zeros_like(zero_or_nan_all)
        handles = [Line2D([], [], color=C_BELOW, lw=2, label=r'Negative predictions, $\hat{s}$')]
        from matplotlib.patches import Patch as _Patch
        for vals, col, lab in [(zero_or_nan_all, C_IN, 'GT = 0 or undefined (NaN)'), (pos_all, '#1baf7a', 'GT > 0')]:
            ax.fill_between(eps_grid, base, base + vals, color=col, alpha=0.35, lw=0, zorder=1)
            base = base + vals
            handles.append(_Patch(facecolor=col, alpha=0.35, label=lab))
        draw_tolerance(ax, label_fs=18, denom='all')
        ax.legend(handles=handles, loc='upper right', fontsize=16)
        ax.set_ylabel('Share of all predictions (%)')
        fig.tight_layout()
        fig.savefig(v2_path, dpi=150)
        fig.savefig(v2_path[:-4] + '.pdf')
        plt.close(fig)
    print(f'saved figure: {v2_path} (+ .pdf) | 전체 후보 대비: ε=1e-7 {bf[0]:.2f}% (GT0+NaN {zero_or_nan_all[0]:.2f}%, GT>0 {pos_all[0]:.2f}%)')

# fig3c: fig3b 곡선 + 같은 축에 음수 예측 크기 히스토그램 (둘 다 '음수 예측 대비 %' → y축 하나)
#   막대: 크기 구간별 음수 예측 비율 (합 100%), 선: ŝ < −ε 비율 (= 막대를 오른쪽부터 누적한 값)
fig3c_path = os.path.join(cfgs.out_dir, f'fig3c_tolerance_hist_{tag}.png')
with plt.rc_context(FIG1_FONT):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    hist_pct = 100 * hb / max(below, 1)
    # 오른쪽 y축: 히스토그램 (구간별 비율), 왼쪽 y축: 누적 곡선
    ax2 = ax.twinx()
    ax2.stairs(hist_pct, lbins, fill=True, color=C_BELOW, alpha=0.35, lw=0, label='Per-bin share (right axis)')
    ax2.set_ylim(0, hist_pct.max() * 1.5)    # 범례 자리
    ax2.set_ylabel('Per-bin share of negative predictions (%)')
    ax2.spines['right'].set_visible(True)
    ax2.grid(False)
    draw_tolerance(ax, label_fs=18)
    ax.lines[0].set_label(r'Negative predictions, $\hat{s}$ (left axis)')
    ax.set_ylabel(r'Negative predictions with $\hat{s} < -\epsilon$ (%)')
    ax.set_zorder(ax2.get_zorder() + 1)      # 곡선/점이 막대 위에 오도록
    ax.patch.set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper right')
    fig.tight_layout()
    fig.savefig(fig3c_path, dpi=150)
    fig.savefig(fig3c_path[:-4] + '.pdf')
    plt.close(fig)
print(f'saved figure: {fig3c_path} (+ .pdf)')

# caption 용 정보
i4 = int(np.argmin(np.abs(np.log10(eps_grid) + 4))); i3 = int(np.argmin(np.abs(np.log10(eps_grid) + 3)))
print(f"[caption 정보] {SPLIT_LABEL.get(cfgs.split, cfgs.split)} / {cfgs.camera}: N={n:,} candidates, "
      f"{int(d['n_scenes'])} scenes, {int(d['n_annos'])} annotations | s<0 {r['below_0_%']:.2f}% | s>1 {r['above_1']:,}개 | "
      f"max |dev| {max_dev:.1e} | 음수 예측 대비 eps=1e-4: {bf[i4] * n / max(below, 1):.3g}%, "
      f"eps=1e-3: {bf[i3] * n / max(below, 1):.3g}% (음수 예측 {below:,}개)")

print(f"pred: <0 {r['below_0_%']:.3f}% | [0,1] {r['in_0_1_%']:.3f}% | >1 {r['above_1_%']:.3f}% | "
      f"GT==0 {gt_zero_pct:.2f}% (GT 유효 {int(d['n_gt']):,} / {n:,})")
for e in [1e-4, 1e-3, 1e-2, 5e-2]:
    i = int(np.argmin(np.abs(eps_grid - e)))
    print(f"  eps={eps_grid[i]:.0e}: 범위 밖 {bf[i] + af[i]:.3f}%  (<-eps {bf[i]:.3f}%, >1+eps {af[i]:.3f}%)")
