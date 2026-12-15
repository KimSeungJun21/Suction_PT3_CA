"""
all-points raw 결과 (inference_mpt_correct_all_points.py --save_raw) 를
seungjun_analyze_uncertainty_risk_coverage.py 입력 형식(scene_XXXX.npz)으로 변환 (모델 추론 없음, GT 는 CPU 계산)

저장: experiment/seungjun_test/risk_data/<run_name>/<split>_<camera>_allpoints/scene_XXXX.npz
  score(gamma/10), coll_logit, aleatoric, epistemic, gt_seal, gt_wrench, gt_coll, obj_id, anno_idx, obj_npts (+ 메타데이터)

    python seungjun_test/seungjun_collect_risk_from_raw.py                          # seen/similar/novel, 씬당 32장
    python seungjun_test/seungjun_collect_risk_from_raw.py --anno_stride 1          # 256장 전부 (용량/시간 ~8배)
"""
import os
import argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from tqdm import tqdm

from gt_utils import compute_gt

PROJECT_DIR = Path(__file__).resolve().parent.parent
SPLIT_SCENES = {'test_seen': range(100, 130), 'test_similar': range(130, 160), 'test_novel': range(160, 190)}

parser = argparse.ArgumentParser()
parser.add_argument('--dump_dir', default='mpt_ablation_allpoints', help='experiment/ 아래 raw 결과 폴더')
parser.add_argument('--split', default='all', help='all | test_seen | test_similar | test_novel | 콤마로 여러 개')
parser.add_argument('--camera', default='realsense')
parser.add_argument('--anno_stride', type=int, default=8, help='8 = 씬당 32장 (fig1 과 동일)')
parser.add_argument('--run_name', default='allpoints_ablation')
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet')
parser.add_argument('--num_workers', type=int, default=6)
cfgs = parser.parse_args()
splits = list(SPLIT_SCENES) if cfgs.split == 'all' else [s.strip() for s in cfgs.split.split(',')]
ds = None


def one_annotation(args):
    split, scene_idx, anno_idx = args
    raw = np.load(PROJECT_DIR / 'experiment' / cfgs.dump_dir / split / f'scene_{scene_idx:04d}' / cfgs.camera / 'raw' / f'{anno_idx:04d}.npz')
    gamma, nu, alpha, beta = raw['gamma'], raw['nu'], raw['alpha'], raw['beta']
    gt_seal, gt_wrench, gt_coll = compute_gt(ds, scene_idx, anno_idx, raw['points'], raw['normals'])
    return dict(score=(gamma / np.float32(10.0)).astype(np.float32),
                coll_logit=raw['coll_logit'].astype(np.float16),            # collect 스크립트와 같은 dtype
                aleatoric=(beta / (alpha - 1)).astype(np.float32),
                epistemic=(beta / (nu * (alpha - 1))).astype(np.float32),
                gt_seal=gt_seal, gt_wrench=gt_wrench, gt_coll=gt_coll,
                obj_len=raw['obj_len'].astype(np.int32), anno_idx=anno_idx)


if __name__ == '__main__':
    from model_utils.data_loader_suctionnet import PT_dataset
    for split in splits:
        ds = PT_dataset(cfgs.dataset_root, split=split, camera=cfgs.camera, use_color=False)
        out_dir = PROJECT_DIR / 'experiment' / 'seungjun_test' / 'risk_data' / cfgs.run_name / f'{split}_{cfgs.camera}_allpoints'
        os.makedirs(out_dir, exist_ok=True)
        for scene_idx in tqdm(SPLIT_SCENES[split], desc=split):
            out_path = out_dir / f'scene_{scene_idx:04d}.npz'
            if out_path.exists():
                continue
            tasks = [(split, scene_idx, a) for a in range(0, 256, cfgs.anno_stride)]
            with Pool(cfgs.num_workers) as p:
                results = p.map(one_annotation, tasks)
            buf = {k: [] for k in ['score', 'coll_logit', 'aleatoric', 'epistemic', 'gt_seal', 'gt_wrench', 'gt_coll',
                                   'obj_id', 'anno_idx', 'obj_npts']}
            n_obj = 0
            for r in results:
                for k in ['score', 'coll_logit', 'aleatoric', 'epistemic', 'gt_seal', 'gt_wrench', 'gt_coll']:
                    buf[k].append(r[k])
                buf['obj_id'].append(np.repeat(np.arange(n_obj, n_obj + len(r['obj_len']), dtype=np.int32), r['obj_len']))
                buf['anno_idx'].append(np.full(len(r['obj_len']), r['anno_idx'], dtype=np.int16))
                buf['obj_npts'].append(r['obj_len'])
                n_obj += len(r['obj_len'])
            out = {k: np.concatenate(v) for k, v in buf.items()}
            tmp = str(out_path) + '.tmp.npz'
            np.savez(tmp, **out, split=split, camera=cfgs.camera, num_pt=0, anno_stride=cfgs.anno_stride,
                     run_name=cfgs.run_name, source=str(PROJECT_DIR / 'experiment' / cfgs.dump_dir))
            os.replace(tmp, out_path)   # 끊겨도 반쯤 쓴 파일이 남지 않도록 (다시 실행하면 이어서)
