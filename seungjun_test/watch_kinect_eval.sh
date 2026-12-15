#!/bin/bash
# kinect all-points ablation 평가 진행 상황 (현재 realsense 평가가 끝나면 자동 시작)
#   watch -n 60 bash seungjun_test/watch_kinect_eval.sh      (MPT_0402_2head_DWAloss 에서 실행)
cd "$(dirname "$0")/.." || exit 1
E=experiment/mpt_ablation_allpoints
cnt() { ls "$1" 2>/dev/null | grep -vc tmp; }

echo "===== $(date '+%m-%d %H:%M:%S')  kinect all-points 평가 ====="
if ps -p 4175732 >/dev/null 2>&1; then
  echo "상태: 대기 중 (realsense 평가 PID 4175732 진행 중 → 끝나면 자동 시작)"
  r=""
  for v in total_exneg total_clip0; do
    for sp in test_similar test_novel; do r="$r ${v#total_}/${sp#test_}=$(cnt $E/eval_scenes/$v/realsense/$sp)/30"; done
  done
  echo "  realsense 남은 작업:$r"
else
  n=$(systemctl --user list-units --type=scope --no-legend --no-pager 2>/dev/null | grep -c 'camera kinect')
  echo "상태: kinect 평가 $( [ "$n" -gt 0 ] && echo '실행 중' || echo '실행 중 아님 (완료 또는 시작 전)')"
fi
echo
printf "%-10s %-10s %-10s %-10s\n" "variant" "seen" "similar" "novel"
for v in total score collision ale epi; do
  row=""
  for sp in test_seen test_similar test_novel; do
    n=$(cnt $E/eval_scenes/$v/kinect/$sp)
    mark=$( [ -f $E/ap_${sp}_kinect_${v}.npy ] && echo "✅" || echo "  ")
    row="$row $(printf '%2s/30 %s ' "$n" "$mark")"
  done
  printf "%-10s%s\n" "$v" "$row"
done
echo
err=$(tr '\r' '\n' < log/eval_ablation_allpoints_kinect.log 2>/dev/null | grep -ciE 'error|traceback|killed')
echo "로그 에러: $err   (log/eval_ablation_allpoints_kinect.log)"
