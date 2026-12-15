#!/usr/bin/env bash
# All object query points -> uncertainty-corrected score -> per-object top200.
# Resume only within the same checkpoint/configuration/output directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python_bin=/home/seungjun/anaconda3/envs/My_PT_v2/bin/python
run_dir=mpt_evidence_correct_allpoints_top200_timed

"$python_bin" -u inference_mpt_correct_all_points.py \
    --split all \
    --camera realsense \
    --checkpoint_path runs_PT/latest_model.pth \
    --dataset_root /home/seungjun/My_ws/graspnet_data/suctionnet \
    --dump_dir "$run_dir" \
    --top_k 200 \
    --chunk_size 1024 \
    --num_workers 4 \
    --gpu_id 0 \
    --skip_existing

"$python_bin" experiment/seungjun_test/seungjun_summarize_allpoints.py \
    --timing_dir "experiment/$run_dir/timing" \
    --out "experiment/$run_dir/timing/summary.json"
