"""
eval_mpt.py 와 같은 평가 (suctionnetAPI 의 eval_scene 그대로 사용), 프로세스 관리만 변경
- suction_nms C 확장이 호출마다 메모리를 반환하지 않음 (점 20만 개 기준 ~10MB/annotation)
  → 기존 Pool worker는 씬을 계속 이어서 처리하므로 메모리가 수십 GB까지 누적
- 여기서는 씬 1개마다 worker 프로세스를 새로 띄움 (maxtasksperchild=1) → 누수가 씬 1개 분량으로 제한
- 씬별 결과를 experiment/<dump_dir>/eval_scenes/<camera>/<split>/scene_xxxx.npy 로 저장 → 끊겨도 이어서 실행
- 최종 AP 집계/출력/저장(ap_<split>_<camera>.npy)은 eval_seen/eval_similar/eval_novel 과 동일
- --variant: inference_mpt_correct_all_points.py --save_raw 결과(raw/xxxx.npz)에서 ablation variant 점수를 바로 계산해서 평가
  (score / collision / ale / epi / total, 정의는 ablation_scores.py). eval 계산은 그대로, 입력 파일 읽는 부분만 교체
"""
from suctionnetAPI import SuctionNetEval
import os
import numpy as np
import argparse
import random
import warnings
from multiprocessing import Pool
warnings.filterwarnings("ignore", category=RuntimeWarning)

np.random.seed(0)
random.seed(0)

SPLIT_SCENES = {
    'test_seen': range(100, 130),
    'test_similar': range(130, 160),
    'test_novel': range(160, 190),
}
SPLIT_NAME = {'test_seen': 'Seen', 'test_similar': 'Similar', 'test_novel': 'Novel'}

_evaluator = None


def _eval_one_scene(args):
    """worker: 씬 1개 평가 후 저장 (프로세스는 이 작업 후 종료됨)"""
    root, camera, result_path, split, scene_id, out_path, pos, variant, top_k = args
    global _evaluator
    if _evaluator is None:
        _evaluator = SuctionNetEval(root=root, camera=camera)
    if variant is not None:
        # eval_scene 이 읽는 .../suction/xxxx.npz 대신 .../raw/xxxx.npz 에서 variant 점수로 (N,7) 배열 생성
        from suctionnetAPI.suction import SuctionGroup
        from ablation_scores import load_raw, suction_array, raw_path_from_suction_path

        def from_raw(self, npy_file_path):
            self.suction_group_array = suction_array(load_raw(raw_path_from_suction_path(npy_file_path)), variant, top_k)
            return self
        SuctionGroup.from_npy = from_raw
    scene_acc = np.array(_evaluator.eval_scene(scene_id, split, result_path, pos))  # (256, 50, 4)
    np.save(out_path + '.tmp.npy', scene_acc)
    os.replace(out_path + '.tmp.npy', out_path)   # 반쯤 쓴 파일이 남지 않도록
    return scene_id


def print_ap(res, camera, name):
    """suctionnetAPI eval_seen/eval_similar/eval_novel 과 동일한 집계/출력"""
    ap_top50 = np.mean(res[:, :, :50, :])
    print('\nEvaluation Result of Top 50 Suctions:\n----------\n{}, AP {}={:6f}'.format(camera, name, ap_top50))
    for i, t in enumerate(['0.2', '0.4', '0.6', '0.8']):
        print('----------\n{}, AP{} {}={:6f}'.format(camera, t, name, np.mean(res[..., :50, i])))
    ap_top1 = np.mean(res[:, :, :1, :])
    print('\nEvaluation Result of Top 1 Suction:\n----------\n{}, AP {}={:6f}'.format(camera, name, ap_top1))
    for i, t in enumerate(['0.2', '0.4', '0.6', '0.8']):
        print('----------\n{}, AP{} {}={:6f}'.format(camera, t, name, np.mean(res[..., :1, i])))
    return ap_top50, ap_top1


def evaluate(cfgs, split, variant=None):
    result_path = os.path.join('experiment', cfgs.dump_dir)
    if variant is not None and cfgs.top_k > 0:
        variant_tag = f'{variant}_top{cfgs.top_k}'   # 결과 폴더/파일 이름용
    else:
        variant_tag = variant
    tag = f'[{split}]' if variant is None else f'[{variant_tag} | {split}]'
    if variant is None:
        scene_dir = os.path.join(result_path, 'eval_scenes', cfgs.camera, split)
    else:
        scene_dir = os.path.join(result_path, 'eval_scenes', variant_tag, cfgs.camera, split)
    os.makedirs(scene_dir, exist_ok=True)

    if not os.path.isdir(os.path.join(result_path, split)):
        print(f'{tag} inference 결과 없음 ({os.path.join(result_path, split)}) → skip')
        return
    scene_ids = [int(s) for s in cfgs.scenes.split(',')] if cfgs.scenes else list(SPLIT_SCENES[split])
    out_paths = {s: os.path.join(scene_dir, 'scene_%04d.npy' % s) for s in scene_ids}
    todo = [s for s in scene_ids if not os.path.exists(out_paths[s])]
    print(f'{tag} 씬 {len(scene_ids)}개 중 {len(scene_ids) - len(todo)}개 완료됨, {len(todo)}개 평가')

    if todo:
        tasks = [(cfgs.dataset_root, cfgs.camera, result_path, split, s, out_paths[s], i % cfgs.num_workers, variant, cfgs.top_k)
                 for i, s in enumerate(todo)]
        with Pool(processes=cfgs.num_workers, maxtasksperchild=1) as p:
            for _ in p.imap_unordered(_eval_one_scene, tasks):
                pass

    if cfgs.scenes:   # 일부 씬만 돌린 경우 (테스트) 최종 집계 생략
        for s in scene_ids:
            print('scene %04d Mean AP: %.6f' % (s, np.mean(np.load(out_paths[s]))))
        return
    res = np.array([np.load(out_paths[s]) for s in scene_ids])   # (30, 256, 50, 4)
    if variant is not None:
        print(f'\n===== variant: {variant_tag} =====')
    print_ap(res, cfgs.camera, SPLIT_NAME[split])
    suffix = '' if variant is None else '_' + variant_tag
    save_dir = os.path.join(result_path, 'ap_{}_{}{}.npy'.format(split, cfgs.camera, suffix))
    np.save(save_dir, res)
    print(f"Results saved to: {save_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default='all', help='all | test_seen | test_similar | test_novel | 콤마로 여러 개')
    parser.add_argument('--camera', default='realsense')
    parser.add_argument('--dump_dir', default='mpt_evidence_correct_10_allpoints')
    parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet')
    parser.add_argument('--num_workers', type=int, default=4, help='동시에 평가할 씬 수 (worker당 최대 ~9GB)')
    parser.add_argument('--scenes', default=None, help='특정 씬만 (테스트용, 예: 100,101)')
    parser.add_argument('--variant', default=None,
                        help='raw 결과로 ablation 평가: score | collision | ale | epi | total | all | 콤마로 여러 개 '
                             '| filt_<ale|epi|total>_<pct> (불확실성 상위 pct%% 제외) (지정 안 하면 기존처럼 suction npz 평가)')
    parser.add_argument('--top_k', type=int, default=-1, help='--variant 와 함께: 물체별 상위 top_k 개만 평가 (1024 기준 inference는 200)')
    cfgs = parser.parse_args()
    print(cfgs)
    splits = list(SPLIT_SCENES) if cfgs.split == 'all' else [s.strip() for s in cfgs.split.split(',')]
    if cfgs.variant is None:
        variants = [None]
    else:
        from ablation_scores import VARIANTS, parse_variant
        variants = list(VARIANTS) if cfgs.variant == 'all' else [v.strip() for v in cfgs.variant.split(',')]
        for v in variants:
            parse_variant(v)   # 잘못된 이름이면 여기서 에러
    for variant in variants:
        for split in splits:
            evaluate(cfgs, split, variant)
