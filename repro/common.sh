# common.sh: shared settings and helper functions, loaded by every job script.
# ============================================================
# EDIT THESE PATHS ONCE so they match where your files are on Perlmutter.
# (If you already edited them in the older common.sh, copy those lines here.)
# ============================================================
REPO=$PSCRATCH/VideoMAE                                # folder that contains run_mae_pretraining.py
VENV=""                                                # no venv: packages are pip --user installs on top of NERSC's PyTorch
LIST_DIR=$SCRATCH/data/ucf101                          # folder with train.csv, val.csv, test.csv
AUTHORS_PRETRAIN_CKPT=$SCRATCH/checkpoints/ucf101_pretrain_authors.pth   # authors' PRE-trained model (94.2M params)
AUTHORS_FINETUNE_CKPT=$SCRATCH/checkpoints/ucf101_finetune_authors.pth   # authors' FINE-tuned model (86.3M params)
RUNS_DIR=$SCRATCH/videomae_runs                        # where every run's outputs go
# ============================================================

# Load NERSC's PyTorch. Pin the version: your --user packages (timm, decord) live in a
# folder specific to pytorch 2.13.0 (~/.local/perlmutter/pytorch2.13.0).
module load pytorch/2.13.0
if [ -n "$VENV" ]; then source "$VENV/bin/activate"; fi   # only activate a venv if one is set

# Distributed setup: the first node in the job acts as the "meeting point" for all processes.
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export OMP_NUM_THREADS=1      # stops each process from creating too many CPU threads
export NCCL_DEBUG=WARN        # only print NCCL (GPU communication) warnings
export PYTHONUNBUFFERED=1     # print logs immediately (the speed probe reads them while training runs)

GPUS=$((SLURM_NNODES * 4))    # Perlmutter GPU nodes have 4 A100s each

# The command that starts node_run.sh once on every node (node_run.sh starts the 4 GPU processes).
# --kill-on-bad-exit=1: if the task on one node fails, Slurm stops the other nodes right away
# instead of leaving them waiting.
SRUN_CMD=(srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=128
          --kill-on-bad-exit=1 "$SLURM_SUBMIT_DIR/node_run.sh")

# ---- Hang protection (added after J3 62395360 hung for 48 min at epoch 974) ----
HANG_LIMIT=${HANG_LIMIT:-300}     # seconds with no new output line = "hung" (normal gaps are < 30 s)
MAX_RELAUNCH=${MAX_RELAUNCH:-2}   # how many times to restart after a hang, within the same job
WATCH_EVERY=${WATCH_EVERY:-30}    # how often (seconds) the watchdog checks

# run_with_watchdog <python script> <args...>: run training once. Every output line also
# refreshes a small "heartbeat" file. If no line arrives for HANG_LIMIT seconds,
# stop the training step and return 99 (meaning "killed because of a hang").
run_with_watchdog() {
  local hb pid silent
  hb=$(mktemp)                                    # heartbeat file on the local disk, not Lustre
  # Start training in the background. Each line is printed as usual (so tee still logs it)
  # and also written to the heartbeat file, which updates the file's "last modified" time.
  "${SRUN_CMD[@]}" "$@" > >(while IFS= read -r line; do
                               printf '%s\n' "$line"            # pass the line on to tee
                               printf '%s\n' "$line" > "$hb"    # refresh the heartbeat
                             done) 2>&1 &
  pid=$!                                          # process ID of srun
  while kill -0 "$pid" 2>/dev/null; do            # while training is still running
    sleep "$WATCH_EVERY"
    silent=$(( $(date +%s) - $(stat -c %Y "$hb") ))   # seconds since the last output line
    if [ "$silent" -gt "$HANG_LIMIT" ]; then
      echo "WATCHDOG: no output for ${silent} s -> treating this as a hang, stopping training"
      kill -TERM "$pid"; sleep 1; kill -TERM "$pid" 2>/dev/null   # 2 signals = srun stops the step
      for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
      if kill -0 "$pid" 2>/dev/null && [ -n "$SLURM_JOB_ID" ]; then  # still alive: force-kill the step
        squeue -h -s -j "$SLURM_JOB_ID" -o %i | grep -vE '\.(batch|extern)$' \
          | xargs -r scancel --signal=KILL
      fi
      wait "$pid" 2>/dev/null; rm -f "$hb"
      return 99
    fi
  done
  wait "$pid"; local status=$?                    # training ended by itself: keep its exit code
  rm -f "$hb"; return "$status"
}

# launch <python script> <args...>: run training on all nodes and wait for it to finish.
# After a hang, it starts training again (up to MAX_RELAUNCH times). VideoMAE's auto-resume
# then continues from the newest checkpoint-*.pth in the output folder.
# A normal crash (a real error) is NOT retried: it would just fail the same way again.
launch() {
  local attempt=0 status
  while true; do
    run_with_watchdog "$@"; status=$?
    [ "$status" -ne 99 ] && return "$status"      # finished or crashed: done
    attempt=$((attempt + 1))
    if [ "$attempt" -gt "$MAX_RELAUNCH" ]; then
      echo "WATCHDOG: hung $attempt times, giving up"; return 1
    fi
    if [ -n "$SLURM_JOB_ID" ] && [ "$(time_left_sec)" -lt 900 ]; then
      echo "WATCHDOG: less than 15 min left, not restarting"; return 1
    fi
    echo "WATCHDOG: restart $attempt of $MAX_RELAUNCH (resumes from the newest checkpoint)"
    sleep 30                                      # let the GPUs free their memory
    export MASTER_PORT=$((29500 + attempt))       # fresh port, in case the old one is still held
  done
}

# time_left_sec: how many seconds this job has before Slurm's time limit stops it.
time_left_sec() {
  local end
  end=$(scontrol show job "$SLURM_JOB_ID" | grep -oE 'EndTime=[^ ]+' | cut -d= -f2)
  echo $(( $(date -d "$end" +%s) - $(date +%s) ))
}

# measure_epoch_seconds LOG START END EPOCHS_BETWEEN TIMEOUT <python script> <args...>
#   Starts a short "probe" training run in the background and watches its log.
#   VideoMAE prints a line containing "Total time" at the end of every training epoch
#   (and of every validation pass). We note the clock time when the log has START such
#   lines and again when it has END lines, then stop the probe.
#   Seconds per epoch = (time difference) / EPOCHS_BETWEEN. Prints 0 if it couldn't measure.
measure_epoch_seconds() {
  local log=$1 start=$2 end=$3 between=$4 timeout=$5; shift 5
  MASTER_PORT=29501 "${SRUN_CMD[@]}" "$@" > "$log" 2>&1 &    # different port from the real run
  local pid=$! t0=0 t1=0 waited=0 n
  while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt "$timeout" ]; do
    n=$(grep -c "Total time" "$log")
    if [ "$t0" -eq 0 ] && [ "$n" -ge "$start" ]; then t0=$(date +%s); fi
    if [ "$n" -ge "$end" ]; then t1=$(date +%s); break; fi
    sleep 1; waited=$((waited + 1))
  done
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; sleep 10   # stop the probe, let the GPUs free up
  if [ "$t0" -gt 0 ] && [ "$t1" -gt "$t0" ]; then
    echo $(( (t1 - t0 + between - 1) / between ))              # rounded up, to be safe
  else
    echo 0
  fi
}

# resolve_latest VALUE: if VALUE is "latest:<run folder name>", print the newest checkpoint
# file in that folder; otherwise print VALUE unchanged.
resolve_latest() {
  if [[ "$1" == latest:* ]]; then
    ls "$RUNS_DIR/${1#latest:}"/checkpoint-[0-9]*.pth 2>/dev/null | sort -V | tail -n 1   # numbered epochs only, never checkpoint-best.pth
  else
    echo "$1"
  fi
}
