"""
seungjun_inference_filter_multi.py 로 저장한 여러 dump (<pipeline>_fXX) 를 공식 SuctionNetEval 과 같은 방식으로 한 번에 평가.
- 프레임마다 공식 eval_suction (NMS -> GT 물체 매칭 -> 물체별 top-10 -> collision -> get_suction_score) 을 dump 별로 그대로 호출
- 같은 프레임에서 여러 dump 에 공통으로 나온 점은 GT 가 같으므로 get_suction_score 결과만 캐시해서 재사용
  (GT 는 점 위치/normal, 물체, 프레임 pose 로만 정해짐 -> 결과는 dump 마다 eval_mpt.py 를 돌린 것과 동일)
- precision@k 계산도 SuctionNetEval.eval_scene 과 같은 코드

저장:
  experiment/seungjun_test/filter_eval/<dump_root>_<split>_<camera>/
    per_scene/scene_XXXX.npz   acc (n_dump, 256, 50, 4), names  (--resume 용)
    summary.csv                dump 별 AP_top50 / AP_top1 (+ threshold 별)
    fig_filter_ap.png          제외 비율에 따른 AP
  experiment/<dump_root>/<dump>/ap_<split>_<camera>.npy   (eval_mpt.py 와 같은 형식, 모든 씬 끝났을 때)

사용 예:
  python experiment/seungjun_test/seungjun_eval_filter_multi.py --split test_novel --proc 10 --resume
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):   # 씬 단위 multiprocessing -> 프로세스당 1 스레드
    os.environ.setdefault(_v, '1')
import sys
import glob
import argparse
import time
import numpy as np
from pathlib import Path
from multiprocessing import Pool

import suctionnetAPI.utils.eval_utils as eval_utils
from suctionnetAPI import SuctionNetEval
from suctionnetAPI.suction import SuctionGroup
from suctionnetAPI.utils.eval_utils import create_table_points, transform_points, voxel_sample_points, eval_suction
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

SEUNGJUN_TEST_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SEUNGJUN_TEST_DIR.parents[1]

SPLIT_SCENES = {
    'test_seen': range(100, 130),
    'test_similar': range(130, 160),
    'test_novel': range(160, 190),
}
THRESHOLDS = [0.2, 0.4, 0.6, 0.8]
TOP_K = 50

parser = argparse.ArgumentParser()
parser.add_argument('--split', default='test_novel', choices=list(SPLIT_SCENES.keys()))
parser.add_argument('--camera', default='realsense')
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet')
parser.add_argument('--dump_root', default='seungjun_filter', help='experiment/<dump_root>/<dump> 들을 평가')
parser.add_argument('--dumps', nargs='*', default=None, help='평가할 dump 이름 (기본: dump_root 아래 전부)')
parser.add_argument('--scenes', type=int, nargs='*', default=None)
parser.add_argument('--proc', type=int, default=10, help='씬 단위 병렬 프로세스 수')
parser.add_argument('--out_dir', default=None)
parser.add_argument('--resume', action='store_true', help='per_scene 결과가 있는 씬은 건너뜀')
parser.add_argument('--no_cache', action='store_true', help='get_suction_score 캐시 끄기 (검증용)')
cfgs = parser.parse_args()

DUMP_ROOT = PROJECT_DIR / 'experiment' / cfgs.dump_root
NAMES = cfgs.dumps or sorted(d.name for d in DUMP_ROOT.iterdir() if (d / cfgs.split).is_dir())
OUT_DIR = Path(cfgs.out_dir) if cfgs.out_dir else SEUNGJUN_TEST_DIR / 'filter_eval' / f'{cfgs.dump_root}_{cfgs.split}_{cfgs.camera}'
SCENE_DIR = OUT_DIR / 'per_scene'

# ---------------- get_suction_score 캐시 (프레임 단위) ----------------
_official_get_suction_score = eval_utils.get_suction_score
_CACHE = {}
_STATS = {'hit': 0, 'miss': 0}


def _cached_get_suction_score(suction, model_points, align_mat, camera_pose):
    key = (np.asarray(suction[1:7]).tobytes(), model_points.shape[0], model_points[0].tobytes())
    if key in _CACHE:
        _STATS['hit'] += 1
        return _CACHE[key]
    _STATS['miss'] += 1
    out = _official_get_suction_score(suction, model_points, align_mat, camera_pose)
    _CACHE[key] = out
    return out


if not cfgs.no_cache:
    eval_utils.get_suction_score = _cached_get_suction_score     # eval_suction 이 모듈 전역에서 찾으므로 교체됨

SNE = None


def frame_accuracy(suction_list, smoothness_score_list, wrench_score_list, collision_mask_list):
    """SuctionNetEval.eval_scene 의 프레임 처리와 같은 코드 -> (TOP_K, 4)"""
    suction_list = [x for x in suction_list if len(x[0]) != 0]
    smoothness_score_list = [x for x in smoothness_score_list if len(x) != 0]
    wrench_score_list = [x for x in wrench_score_list if len(x) != 0]
    suction_list = np.concatenate(suction_list)
    smoothness_score_list = np.concatenate(smoothness_score_list)
    wrench_score_list = np.concatenate(wrench_score_list)
    indices = np.argsort(-suction_list[:, 0])
    smoothness_score_list, wrench_score_list = smoothness_score_list[indices], wrench_score_list[indices]
    acc = np.zeros((TOP_K, len(THRESHOLDS)))
    for t, threshold in enumerate(THRESHOLDS):
        for k in range(TOP_K):
            if k + 1 > len(wrench_score_list):
                acc[k, t] = np.sum(((wrench_score_list * smoothness_score_list) >= threshold).astype(np.float32)) / (k + 1)
            else:
                acc[k, t] = np.sum(((wrench_score_list[0:k + 1] * smoothness_score_list[0:k + 1]) >= threshold).astype(np.float32)) / (k + 1)
    return acc


def eval_scene_multi(scene_id):
    t0 = time.time()
    model_list, dense_model_list, _ = SNE.get_scene_models(scene_id, ann_id=0)
    table = create_table_points(1.0, 1.0, 0.05, dx=-0.5, dy=-0.5, dz=-0.05, grid_size=0.01)
    model_sampled_list = [voxel_sample_points(m, 0.005) for m in model_list]
    acc = np.zeros((len(NAMES), 256, TOP_K, len(THRESHOLDS)))
    _STATS['hit'] = _STATS['miss'] = 0
    for ann_id in range(256):
        _, pose_list, camera_pose, align_mat = SNE.get_model_poses(scene_id, ann_id)
        table_trans = transform_points(table, np.linalg.inv(np.matmul(align_mat, camera_pose)))
        _CACHE.clear()
        for d, name in enumerate(NAMES):
            path = DUMP_ROOT / name / cfgs.split / f'scene_{scene_id:04d}' / cfgs.camera / 'suction' / f'{ann_id:04d}.npz'
            suction_group = SuctionGroup().from_npy(str(path))
            out = eval_suction(suction_group, model_sampled_list, dense_model_list, pose_list, align_mat,
                               camera_pose, table=table_trans)
            acc[d, ann_id] = frame_accuracy(*out)
    np.savez(SCENE_DIR / f'scene_{scene_id:04d}.npz', acc=acc.astype(np.float32), names=np.array(NAMES))
    n = _STATS['hit'] + _STATS['miss']
    return scene_id, time.time() - t0, _STATS['miss'], n, acc[:, :, :TOP_K].mean(axis=(1, 2, 3))


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # (pipeline, 표시 이름, 색, 선 모양). base_rand 의 0% 는 base_f00 과 같은 dump
    series = [('base', 'base: remove top-x% uncertainty', '#2a78d6', '-o'),
              ('base_rand', 'base: remove random x%', '#8a8a8a', '--s'),
              ('corrected', 'corrected', '#d85a2a', '-o')]
    by_p = {p: sorted([r for r in summary if r['pipeline'] == p], key=lambda r: r['frac']) for p, *_ in series}
    if by_p['base_rand'] and by_p['base'] and by_p['base'][0]['frac'] == 0:
        by_p['base_rand'] = [by_p['base'][0]] + by_p['base_rand']
    xmax = max([r['frac'] for r in summary] + [0.1])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, title in zip(axes, ['ap_top50', 'ap_top1'], ['AP (top 50)', 'AP (top 1)']):
        ys_at = {}                                                   # x -> 선 series 값들 (라벨 위/아래 결정)
        for p, *_ in series:
            if len(by_p[p]) > 1:
                for r in by_p[p]:
                    ys_at.setdefault(r['frac'], []).append(r[key] * 100)
        for p, label, color, style in series:
            rows = by_p[p]
            if not rows:
                continue
            xs, ys = [r['frac'] for r in rows], [r[key] * 100 for r in rows]
            if len(rows) == 1:                                       # corrected 0% 만 -> 기준선
                ax.axhline(ys[0], color=color, lw=1.5, ls=':', label=f'{label} ({xs[0] * 100:.0f}%) = {ys[0]:.2f}')
                continue
            ax.plot(xs, ys, style, color=color, lw=2, ms=6, label=label)
            for x, y in zip(xs, ys):
                if p == 'base_rand' and x == 0 and by_p['base'] and by_p['base'][0]['frac'] == 0:
                    continue                                         # base_f00 과 같은 점
                above = y >= max(ys_at.get(x, [y]))
                ax.annotate(f'{y:.2f}', (x, y), textcoords='offset points', xytext=(0, 7 if above else -13),
                            ha='center', fontsize=8, color=color)
        ax.set_xlim(-0.03, xmax + 0.03)
        ax.set_xlabel('removed per object (fraction of valid points)')
        ax.set_ylabel('AP (%)')
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f'{cfgs.split} / {cfgs.camera}: filtering -> top-200 -> official eval', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig_filter_ap.png', dpi=150)
    plt.close(fig)


def aggregate(scenes):
    accs = []
    for s in scenes:
        f = SCENE_DIR / f'scene_{s:04d}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        assert list(z['names']) == NAMES, f'{f}: dump 목록이 다름 {list(z["names"])}'
        accs.append(z['acc'])
    if not accs:
        return
    res = np.stack(accs, axis=1)                                     # (n_dump, n_scene, 256, 50, 4)
    complete = len(accs) == len(scenes)
    summary = []
    for d, name in enumerate(NAMES):
        r = res[d]
        p, f = (name.rsplit('_f', 1) + ['0'])[:2]
        row = {'dump': name, 'pipeline': p, 'frac': int(f) / 100.0, 'n_scene': r.shape[0],
               'ap_top50': float(np.mean(r[..., :50, :])), 'ap_top1': float(np.mean(r[..., :1, :]))}
        for t, th in enumerate(THRESHOLDS):
            row[f'ap_top50@{th}'] = float(np.mean(r[..., :50, t]))
            row[f'ap_top1@{th}'] = float(np.mean(r[..., :1, t]))
        summary.append(row)
        if complete:
            np.save(DUMP_ROOT / name / f'ap_{cfgs.split}_{cfgs.camera}.npy', r)
    keys = list(summary[0].keys())
    with open(OUT_DIR / 'summary.csv', 'w') as fp:
        fp.write(','.join(keys) + '\n')
        for row in summary:
            fp.write(','.join(f'{row[k]:.6f}' if isinstance(row[k], float) else str(row[k]) for k in keys) + '\n')
    print(f'\n=== {cfgs.split} / {cfgs.camera}  ({len(accs)}/{len(scenes)} scenes{"" if complete else ", 부분 결과"}) ===')
    print(f'{"dump":<16}{"AP_top50":>10}{"AP_top1":>10}')
    for row in summary:
        print(f'{row["dump"]:<16}{row["ap_top50"] * 100:>10.2f}{row["ap_top1"] * 100:>10.2f}')
    plot(summary)
    print(f'saved: {OUT_DIR}/summary.csv, fig_filter_ap.png')


if __name__ == '__main__':
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    scenes = cfgs.scenes if cfgs.scenes else list(SPLIT_SCENES[cfgs.split])
    print('dumps:', NAMES)
    print('out  :', OUT_DIR)
    todo = [s for s in scenes if not (cfgs.resume and (SCENE_DIR / f'scene_{s:04d}.npz').exists())]
    missing = [(n, s) for n in NAMES for s in todo
               if len(glob.glob(str(DUMP_ROOT / n / cfgs.split / f'scene_{s:04d}' / cfgs.camera / 'suction' / '*.npz'))) != 256]
    if missing:
        sys.exit(f'dump 가 256장이 아닌 (dump, scene): {missing[:10]} ... (총 {len(missing)})')
    SNE = SuctionNetEval(root=cfgs.dataset_root, camera=cfgs.camera)
    t0 = time.time()
    with Pool(processes=min(cfgs.proc, max(len(todo), 1))) as pool:
        for i, (sid, dt, miss, n, ap) in enumerate(pool.imap_unordered(eval_scene_multi, todo), 1):
            print(f'[{i}/{len(todo)}] scene {sid}: {dt / 60:.1f} min, get_suction_score {miss}/{n} 회 실제 계산 | '
                  + ' '.join(f'{nm}={a * 100:.2f}' for nm, a in zip(NAMES, ap)), flush=True)
    print(f'total {(time.time() - t0) / 60:.1f} min')
    aggregate(scenes)
