#!/bin/bash
# 음수 gamma 처리 (total / clip0 / exneg) 평가 진행 상황
#   watch -n 30 bash seungjun_test/watch_negclip.sh      (MPT_0402_2head_DWAloss 에서 실행)
cd "$(dirname "$0")/.." || exit 1
E=experiment
cnt() { ls "$1" 2>/dev/null | grep -vc tmp; }
done_mark() { [ -f "$1" ] && echo "✅" || echo "  "; }

echo "===== $(date '+%H:%M:%S')  음수 gamma 처리 평가 (realsense) ====="
printf "%-13s %-8s %-10s %-10s %-10s\n" "" "split" "total" "clip0" "exneg"
for sp in test_seen test_similar test_novel; do
  s=${sp#test_}
  # 1024 (top200)
  row=""
  for v in total total_clip0 total_exneg; do
    n=$(cnt $E/mpt_ablation_1024/eval_scenes/${v}_top200/realsense/$sp)
    row="$row $(printf '%2s/30 %s' "$n" "$(done_mark $E/mpt_ablation_1024/ap_${sp}_realsense_${v}_top200.npy)")"
  done
  printf "%-13s %-8s%s\n" "1024" "$s" "$row"
done
for sp in test_seen test_similar test_novel; do
  s=${sp#test_}
  row=""
  for v in total total_clip0 total_exneg; do
    if [ "$sp" = test_seen ] && [ "$v" = total ]; then
      row="$row $(printf '%-9s' '기존결과✅')"; continue
    fi
    n=$(cnt $E/mpt_ablation_allpoints/eval_scenes/$v/realsense/$sp)
    row="$row $(printf '%2s/30 %s' "$n" "$(done_mark $E/mpt_ablation_allpoints/ap_${sp}_realsense_${v}.npy)")"
  done
  printf "%-13s %-8s%s\n" "all points" "$s" "$row"
done
echo
raw=$(find $E/mpt_ablation_1024/test_similar -path '*raw/*.npz' ! -name '*.tmp.npz' 2>/dev/null | wc -l)
echo "1024 similar raw inference: $raw/7680"
inf=$(ps -eo ppid,args | grep '[p]ython inference_mpt_correct_all_points.py --sample_1024' | awk '$1==2899' | wc -l)
ev=$(systemctl --user list-units --type=scope --no-legend --no-pager 2>/dev/null | grep -c 'eval_mpt_safe')
wait_n=$(ps -eo args | grep '^bash -c' | grep -c 'eval_mpt_safe')
echo "실행 중: inference ${inf}개 | eval ${ev}개 | 다음 순서 대기 중인 체인 ${wait_n}개"
err=$(cat log/eval_negclip_*.log log/infer_ablation_1024_similar.log 2>/dev/null | tr '\r' '\n' | grep -ciE 'error|traceback|killed')
echo "로그 에러: $err"
