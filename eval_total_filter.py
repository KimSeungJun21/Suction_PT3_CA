"""
total uncertainty(u_t) 관련만 평가: (e) total(곱하기 보정) + filt_total_<p>(불확실성 상위 p% 제거)
                                  + lcb_total_<k>(점수 − k·σ, σ = sqrt(u_t/100))
eval 계산은 eval_mpt_safe.py 와 동일 (raw 결과에서 점수 계산, 씬별 저장 → 끊겨도 이어서 실행)

    python eval_total_filter.py                                   # 기본: 1024 novel realsense, top200, 10/20/30%
    python eval_total_filter.py --ratios 5,10,20,30,40            # 비율 바꾸기
    python eval_total_filter.py --summary_only                    # 저장된 결과로 표만 출력

필터링 (물체별): 충돌 예측 점 제외 → 남은 점 중 u_t 상위 p% 제외 → 남은 점을 gamma/10 순으로 top_k
"""
import os
import argparse
import numpy as np
from eval_mpt_safe import evaluate, SPLIT_SCENES

parser = argparse.ArgumentParser()
parser.add_argument('--dump_dir', default='mpt_ablation_1024')
parser.add_argument('--camera', default='realsense')
parser.add_argument('--split', default='test_novel', help='test_seen | test_similar | test_novel | all | 콤마로 여러 개')
parser.add_argument('--top_k', type=int, default=200, help='물체별 상위 몇 개 평가 (1024 기준 200, all points는 -1)')
parser.add_argument('--ratios', default='10,20,30', help='제거할 u_t 상위 비율 %% (콤마로 여러 개)')
parser.add_argument('--no_total', action='store_true', help='(e) total(곱하기 보정)은 평가하지 않음')
parser.add_argument('--lcb', default='', help='점수 − k·σ (σ = sqrt(u_t/100)) 의 k 값들, 콤마로 여러 개 (예: 1 또는 0.5,1,2)')
parser.add_argument('--num_workers', type=int, default=5)
parser.add_argument('--dataset_root', default='/home/seungjun/My_ws/graspnet_data/suctionnet')
parser.add_argument('--scenes', default=None)
parser.add_argument('--summary_only', action='store_true')
cfgs = parser.parse_args()

splits = list(SPLIT_SCENES) if cfgs.split == 'all' else [s.strip() for s in cfgs.split.split(',')]
variants = ([] if cfgs.no_total else ['total']) + [f'filt_total_{r.strip()}' for r in cfgs.ratios.split(',') if r.strip()] \
    + [f'lcb_total_{k.strip()}' for k in cfgs.lcb.split(',') if k.strip()]


def summary():
    result_path = os.path.join('experiment', cfgs.dump_dir)
    tk = f'_top{cfgs.top_k}' if cfgs.top_k > 0 else ''
    print(f'\n===== {cfgs.dump_dir} / {cfgs.camera}  (Top-50 AP / Top-1 AP, [Top-50 AP0.2 0.4 0.6 0.8]) =====')
    for split in splits:
        print(f'[{split}]')
        for v in variants:
            path = os.path.join(result_path, f'ap_{split}_{cfgs.camera}_{v}{tk}.npy')
            if not os.path.exists(path):
                print(f'  {v:16s} (아직 없음)')
                continue
            a = np.load(path)
            th = ' '.join(f'{100 * a[..., :50, i].mean():.2f}' for i in range(4))
            print(f'  {v:16s} {100 * a[..., :50, :].mean():6.2f} / {100 * a[..., :1, :].mean():6.2f}   [{th}]')


if __name__ == '__main__':
    print(cfgs)
    print('평가할 variant:', variants)
    if not cfgs.summary_only:
        cfgs.variant = ','.join(variants)
        for v in variants:
            for split in splits:
                evaluate(cfgs, split, v)
    summary()
