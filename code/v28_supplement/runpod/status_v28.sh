#!/usr/bin/env bash
# TREMOR v28 supplement: progress of both run folders.
#   bash runpod/status_v28.sh
W="${TREMOR_WORK:-/workspace/tremor}"
echo "run_v28.sh processes: $(pgrep -fc 'runpod/run_v28.sh')   python processes: $(pgrep -fc 'tremor_v28_script.py')"
for d in "$W"/tremor_runs_v28_*; do
  [ -d "$d" ] || continue
  echo "=== $d"
  ls "$d" | grep -E '^DONE_' | tr '\n' ' '; echo
  for f in traces active ablation; do
    n=$(cat "$d/$f"/ledger*.jsonl 2>/dev/null | wc -l); e=$(cat "$d/$f"/ledger*.jsonl 2>/dev/null | grep -c '"error"')
    echo "  $f: $n records, $e with an error"
  done
  tail -n 2 "$d"/logs/run_log*.txt 2>/dev/null | grep -v '^$' | tail -n 8
  [ -f "$d/v28_deadline.json" ] && python -c "import json,time,sys; print('  hours left until the deadline: %.1f' % ((json.load(open(sys.argv[1]))['deadline']-time.time())/3600))" "$d/v28_deadline.json"
  echo "  ERROR lines: $(cat "$d"/logs/run_log*.txt 2>/dev/null | grep -c ' ERROR ')   memory retries: $(cat "$d"/logs/run_log*.txt 2>/dev/null | grep -c 'GPU memory error')   Python tracebacks outside the log: $(cat "$d"/logs/*.out 2>/dev/null | grep -c '^Traceback')"
  grep -h -E ' ERROR ' "$d"/logs/run_log*.txt 2>/dev/null | tail -n 3
done
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
