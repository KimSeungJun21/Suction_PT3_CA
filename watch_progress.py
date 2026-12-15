"""
all-points inference 진행 상황 대시보드 (Ctrl+C 로 종료, 실행 중인 inference에는 영향 없음)
    python watch_progress.py                                  # 기본: mpt_ablation_allpoints / realsense / raw
    python watch_progress.py --dump_dir mpt_evidence_correct_10_allpoints --subdir suction
"""
import os
import sys
import time
import glob
import shutil
import argparse
import subprocess
from collections import deque

SPLITS = {'test_seen': range(100, 130), 'test_similar': range(130, 160), 'test_novel': range(160, 190)}
PER_SPLIT = 30 * 256

parser = argparse.ArgumentParser()
parser.add_argument('--dump_dir', default='mpt_ablation_allpoints')
parser.add_argument('--camera', default='realsense')
parser.add_argument('--subdir', default='raw', help='raw (--save_raw) | suction')
parser.add_argument('--log', default='log/infer_ablation_raw.log')
parser.add_argument('--interval', type=int, default=10, help='새로고침 간격 (초)')
cfgs = parser.parse_args()

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experiment', cfgs.dump_dir)
log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfgs.log)


def count_split(split):
    n, size = 0, 0
    for s in SPLITS[split]:
        for f in glob.glob(os.path.join(root, split, 'scene_%04d' % s, cfgs.camera, cfgs.subdir, '*.npz')):
            if f.endswith('.tmp.npz'):
                continue
            n += 1
            size += os.path.getsize(f)
    return n, size


def bar(frac, width=40):
    k = int(round(frac * width))
    return '█' * k + '░' * (width - k)


def last_log_line():
    try:
        with open(log_path, 'rb') as f:
            f.seek(max(0, os.path.getsize(log_path) - 4000))
            lines = [l for l in f.read().decode(errors='ignore').replace('\r', '\n').split('\n') if l.strip()]
        errs = [l for l in lines if 'Error' in l or 'Traceback' in l or 'Killed' in l]
        return (errs[-1] if errs else lines[-1] if lines else '').strip()[:110], bool(errs)
    except OSError:
        return '(로그 없음)', False


def running():
    r = subprocess.run(['pgrep', '-f', 'inference_mpt_correct_all_points.py'], capture_output=True, text=True)
    return len(r.stdout.split()) > 0


def fmt_time(sec):
    sec = int(sec)
    return f'{sec // 3600}시간 {sec % 3600 // 60:02d}분' if sec >= 3600 else f'{sec // 60}분 {sec % 60:02d}초'


history = deque(maxlen=60)   # (time, total_done) 최근 기록으로 속도 계산
try:
    while True:
        counts = {s: count_split(s) for s in SPLITS}
        done = sum(c[0] for c in counts.values())
        size = sum(c[1] for c in counts.values())
        now = time.time()
        history.append((now, done))
        rate = 0.0
        if len(history) >= 2 and history[-1][0] > history[0][0]:
            rate = (history[-1][1] - history[0][1]) / (history[-1][0] - history[0][0])

        total = PER_SPLIT * len(SPLITS)
        disk = shutil.disk_usage(root if os.path.exists(root) else '/')
        avg_mb = size / done / 1e6 if done else 0
        need_gb = avg_mb * (total - done) / 1e3
        log_line, has_err = last_log_line()

        out = ['\033[2J\033[H',
               f'📂 {cfgs.dump_dir} / {cfgs.camera} / {cfgs.subdir}      {time.strftime("%H:%M:%S")}   '
               f'inference {"🟢 실행 중" if running() else "⚪ 멈춤"}', '']
        for s, (n, _) in counts.items():
            out.append(f'  {s:13s} {bar(n / PER_SPLIT)} {n:5d}/{PER_SPLIT} ({100 * n / PER_SPLIT:5.1f}%)')
        out += ['', f'  전체          {bar(done / total)} {done:5d}/{total} ({100 * done / total:5.1f}%)', '']
        if rate > 0:
            out.append(f'  속도 {rate:.2f} 장/초   남은 시간 약 {fmt_time((total - done) / rate)}   '
                       f'예상 종료 {time.strftime("%m-%d %H:%M", time.localtime(now + (total - done) / rate))}')
        else:
            out.append('  속도 계산 중... (몇 번 새로고침 후 표시)')
        warn = '  ⚠️ 디스크 부족 예상!' if need_gb > disk.free / 1e9 else ''
        out.append(f'  디스크 여유 {disk.free / 1e9:.0f}GB   지금까지 {size / 1e9:.1f}GB '
                   f'(장당 {avg_mb:.1f}MB)   남은 예상 {need_gb:.0f}GB{warn}')
        out += ['', f'  로그: {"❌ " if has_err else ""}{log_line}']
        sys.stdout.write('\n'.join(out) + '\n')
        sys.stdout.flush()
        time.sleep(cfgs.interval)
except KeyboardInterrupt:
    print()
