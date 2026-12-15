"""Report all-query point counts from raw NPZs and/or synchronized inference timings."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not a.size:
        return None
    return dict(count=int(a.size), min=float(a.min()), mean=float(a.mean()),
                median=float(np.median(a)), p95=float(np.percentile(a, 95)), max=float(a.max()))


def summarize_raw(root, camera):
    result = {}
    all_objects, all_frames = [], []
    for split in ('test_seen', 'test_similar', 'test_novel'):
        objects, frames, scenes = [], [], set()
        paths = sorted(root.glob(f'{split}/scene_*/{camera}/raw/*.npz'))
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                lengths = data['obj_len'].astype(np.int64)
            if lengths.ndim != 1 or np.any(lengths < 0):
                raise ValueError(f'Invalid obj_len: {path}')
            objects.extend(lengths.tolist())
            frames.append(int(lengths.sum()))
            scenes.add(path.parents[2].name)
        result[split] = dict(scenes=len(scenes), frames=len(frames),
                             object_query_points=distribution(objects), frame_query_points=distribution(frames))
        all_objects.extend(objects)
        all_frames.extend(frames)
        print(f'{split}: {len(paths)} raw frames inspected', flush=True)
    result['all_splits'] = dict(object_query_points=distribution(all_objects),
                                 frame_query_points=distribution(all_frames))
    return result


def summarize_timing(root):
    with (root / 'frames.csv').open(newline='') as file:
        frames = list(csv.DictReader(file))
    with (root / 'objects.csv').open(newline='') as file:
        objects = list(csv.DictReader(file))
    result = {}
    # Keep different hardware/configuration runs separate. Exclude only the flagged first forward.
    for run in sorted({row['run_id'] for row in frames}):
        result[run] = {}
        for split in ('test_seen', 'test_similar', 'test_novel', 'all_splits'):
            selected = [r for r in frames if r['run_id'] == run and
                        (split == 'all_splits' or r['split'] == split)]
            steady = [r for r in selected if r['first_forward'] == '0']
            keys = {(r['split'], r['scene_idx'], r['anno_idx']) for r in steady}
            selected_objects = [r for r in objects if r['run_id'] == run and
                                (r['split'], r['scene_idx'], r['anno_idx']) in keys]
            result[run][split] = dict(
                frames=len(selected), frames_excluding_first=len(steady),
                frame_query_points=distribution([float(r['query_points']) for r in selected]),
                forward_seconds=distribution([float(r['forward_s']) for r in steady]),
                object_query_seconds=distribution([float(r['query_stage_s']) for r in selected_objects
                                                    if r['query_stage_s']]),
                object_query_points=distribution([float(r['query_points']) for r in selected_objects]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw_root', type=Path)
    parser.add_argument('--timing_dir', type=Path)
    parser.add_argument('--camera', default='realsense')
    parser.add_argument('--out', type=Path, help='Optional JSON summary path')
    args = parser.parse_args()
    if args.raw_root is None and args.timing_dir is None:
        parser.error('Provide --raw_root and/or --timing_dir')
    result = {}
    if args.raw_root is not None:
        result['raw_points'] = summarize_raw(args.raw_root, args.camera)
    if args.timing_dir is not None:
        result['timing'] = summarize_timing(args.timing_dir)
    output = json.dumps(result, indent=2)
    print(output)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + '\n')


if __name__ == '__main__':
    main()
