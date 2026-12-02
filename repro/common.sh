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
SRUN_CMD=(srun --nodes="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=128
          "$SLURM_SUBMIT_DIR/node_run.sh")

# launch <python script> <args...>: run training on all nodes and wait for it to finish.
launch() { "${SRUN_CMD[@]}" "$@"; }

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
