#!/bin/bash
# final_report.sh: collect every number for the slides in one place. Run on the login node when jobs are done:
#   bash final_report.sh | tee final_report.txt
cd "$(dirname "$0")" || exit 1
RUNS_DIR=${RUNS_DIR:-$SCRATCH/videomae_runs}    # must match RUNS_DIR in common.sh

echo "===== Accuracy (paper: 91.3% top-1) ====="
grep -H "Top-1" "$RUNS_DIR"/*/train_stdout.log "$RUNS_DIR"/*/eval_stdout.log 2>/dev/null \
  || echo "(no final accuracy found yet)"

echo; echo "===== Epochs actually used (paper: 3200 pretraining, 100 fine-tuning) ====="
for f in "$RUNS_DIR"/*/EPOCHS.txt; do [ -f "$f" ] && echo "$(basename "$(dirname "$f")"): $(cat "$f") epochs"; done

echo; echo "===== GPU utilization and memory per run ====="
for d in "$RUNS_DIR"/*/; do
  if ls "$d"gpu_*.csv >/dev/null 2>&1; then
    echo "--- $(basename "$d")"
    python3 gpu_summary.py "$d"
  fi
done

echo; echo "===== GPU hours ====="
bash usage_report.sh
