#!/usr/bin/env bash
# TREMOR v28 supplement: run headless on a RunPod pod (RTX 4090), with several worker processes on one GPU.
#
#   bash runpod/setup_v28.sh                          # once per pod
#   V28_QUICK=1 bash runpod/run_v28.sh cifar 2        # end-to-end check with 2 sources (about 20 to 30 minutes)
#   nohup bash runpod/run_v28.sh cifar 6    > /workspace/tremor/v28_cifar.out 2>&1 &
#   nohup bash runpod/run_v28.sh imagenet 2 > /workspace/tremor/v28_imagenet.out 2>&1 &
#   bash runpod/status_v28.sh                         # progress
#
# The two datasets use separate run folders, so both commands can run at the same time on one 4090
# (CIFAR-10 workers take about 1.5 GiB each, ImageNet workers about 6 to 8 GiB each).
# Everything resumes: run the same command again after a pod stop.
#
# Optional variables:
#   V28_BUDGET_H=24      hours from the first start of this run folder (the deadline is stored in the folder)
#   V28_RESET_CLOCK=1    set a new deadline of V28_BUDGET_H hours from now
#   V28_MAX_TIER=99      stop after this priority tier (see the tier list in the design note)
#   V28_N_ACT=60 V28_N_OTH=60 V28_N_S2=60 V28_N_ROT=60 V28_N_ABL=50                 CIFAR-10 sources per cell
#   V28_N_ACT_IN=40 V28_N_OTH_IN=10 V28_N_S2_IN=40 V28_N_ROT_IN=20 V28_N_ABL_IN=30  ImageNet sources per cell
#   TREMOR_ENC_EPOCHS=30 epochs of the two CIFAR-10 baseline encoders (as in v27)
#   TREMOR_GPUS="0,1"    GPUs to spread the workers over (default: all)
#   TREMOR_AUTOSTOP=1    stop this pod when the run ends (the volume keeps the results)
set -uo pipefail

DS="${1:-cifar}"; NW="${2:-1}"
case "$DS" in
  cifar) TAG=c10 ;;
  imagenet) TAG=in ;;
  *) echo "usage: bash runpod/run_v28.sh <cifar|imagenet> [workers]"; exit 2 ;;
esac
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TREMOR_WORK="${TREMOR_WORK:-/workspace/tremor}"
export TREMOR_DATASETS="$DS" TREMOR_HEADLESS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
SUF=""; [ "${V28_QUICK:-0}" = "1" ] && SUF="_quick"
export TREMOR_OUT="${TREMOR_OUT:-$TREMOR_WORK/tremor_runs_v28_${TAG}${SUF}}"
export TREMOR_DATA="${TREMOR_DATA:-$TREMOR_WORK/tremor_data_v1}"
mkdir -p "$TREMOR_OUT/logs"

# The notebook is the source: its code cells become one script at every start (no Jupyter needed), so after a fix
# only the notebook has to be uploaded again. Without a notebook the .py next to it is used.
PY="$TREMOR_OUT/tremor_v28_script.py"
if [ -f "$REPO/tremor_v28_supplement.ipynb" ]; then
  python - "$REPO/tremor_v28_supplement.ipynb" "$PY" <<'PYEOF'
import io, json, sys
nb = json.load(io.open(sys.argv[1], encoding="utf-8"))
src = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
io.open(sys.argv[2], "w", encoding="utf-8").write(src + "\n")
PYEOF
else
  cp "$REPO/tremor_v28_supplement.py" "$PY"
fi
[ -s "$PY" ] || { echo "no script at $PY: upload tremor_v28_supplement.ipynb next to the runpod folder"; exit 2; }
if pgrep -f "tremor_runs_v28_${TAG}${SUF}/tremor_v28_script.py" >/dev/null; then
  echo "a v28 run for $DS is already active in $TREMOR_OUT. Stop it first: pkill -f run_v28.sh; pkill -f tremor_v28_script.py"; exit 3
fi

if [ -n "${TREMOR_GPUS:-}" ]; then IFS=',' read -r -a GPUS <<< "$TREMOR_GPUS"; else
  mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null); fi
[ "${#GPUS[@]}" -ge 1 ] || GPUS=(0)
THREADS=$(( $(nproc) / NW )); [ "$THREADS" -ge 1 ] || THREADS=1

say() { echo "$(date '+%m-%d %H:%M:%S') [run_v28.sh] $*"; }

# the deadline is written once by the first process; workers must never reset it
if [ "${V28_RESET_CLOCK:-0}" = "1" ]; then rm -f "$TREMOR_OUT/v28_deadline.json"; fi
export V28_RESET_CLOCK=0

main() {      # main <phases>: one process, all sources
  say "main process, phases: $1"
  V28_PHASES="$1" TREMOR_SHARD="" python -u "$PY" >> "$TREMOR_OUT/logs/main.out" 2>&1
  say "main process ended with code $?"
}

workers() {   # workers <phases>: NW processes, worker i takes the sources j with j % NW == i
  say "$NW workers on GPU(s) ${GPUS[*]}, phases: $1"
  local pids=()
  for i in $(seq 0 $((NW - 1))); do
    CUDA_VISIBLE_DEVICES="${GPUS[$((i % ${#GPUS[@]}))]}" OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
      V28_PHASES="$1" TREMOR_SHARD="$i/$NW" python -u "$PY" >> "$TREMOR_OUT/logs/worker_$i.out" 2>&1 &
    pids+=($!)
    sleep 4      # run_meta.json is rewritten at every start; do not start two processes in the same second
  done
  for p in "${pids[@]}"; do wait "$p" || say "worker $p ended with an error (see logs/worker_*.out)"; done
  say "workers finished"
}

say "dataset=$DS workers=$NW out=$TREMOR_OUT"
if [ "$NW" -le 1 ]; then
  main "prep,s2,s3,active,coupling,scale,report"
else
  main "prep"                       # data, models, encoders, LOOKALIKE, attack sources
  workers "s2"                      # standard attacks with signatures (corrected Sign-OPT first)
  main "s2,s3,coupling,scale,report" # close s2, calibrate (v27 grid and fine grid), kappa, frontier, D.5, large store
  workers "active"                  # adaptive runs and ablation rows, by tier
  main "active,report"              # close the phase, final report and zip
fi
say "done. Report: $TREMOR_OUT/v28_report.md   Bundle: $(ls "$TREMOR_OUT"/tremor_results_v28_*.zip 2>/dev/null | tail -1)"

if [ "${TREMOR_AUTOSTOP:-0}" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null 2>&1; then
  say "TREMOR_AUTOSTOP=1: stopping pod $RUNPOD_POD_ID"
  runpodctl stop pod "$RUNPOD_POD_ID"
fi
