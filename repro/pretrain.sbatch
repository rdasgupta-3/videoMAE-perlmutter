#!/bin/bash
# pretrain.sbatch: VideoMAE pretraining on UCF-101, sized automatically to fit the time limit.
#
# How it picks the number of epochs (so you don't have to watch it):
#   1. A short probe run measures how many seconds one epoch takes on these nodes.
#   2. It computes how many epochs fit in the job's remaining time, minus a 30-minute safety margin,
#      capped at the paper's 3200. The number is saved in EPOCHS.txt.
#   3. It runs real pretraining with that many epochs, so the learning-rate schedule finishes properly.
# If the job is restarted, it reuses EPOCHS.txt and resumes from the latest checkpoint.
#
# Normally submitted by submit_all.sh. On its own:  sbatch -t 11:00:00 pretrain.sbatch
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH -t 11:00:00
#SBATCH -J vmae_pretrain
#SBATCH -o logs/%x-%j.out

set -o pipefail   # if training crashes, the job fails too (otherwise tee's success hides it)
source "$SLURM_SUBMIT_DIR/common.sh"

TOTAL_BATCH=192                          # paper: 24 clips/GPU x 8 GPUs; keep this fixed
PER_GPU_BATCH=$((TOTAL_BATCH / GPUS))    # 2 nodes -> 24, 4 nodes -> 12
RUN_DIR=$RUNS_DIR/pretrain_main          # fixed name, so a restarted job resumes the same run
mkdir -p "$RUN_DIR"
cd "$REPO"

# Settings shared by the probe and the real run.
# CHECK against the authors' scripts/ucf101/...epoch_3200/pretrain.sh; use their values if different.
ARGS=(run_mae_pretraining.py
  --data_path "$LIST_DIR/train.csv"
  --mask_type tube --mask_ratio 0.75
  --model pretrain_videomae_base_patch16_224 --decoder_depth 4
  --lr 3e-4                              # paper's base LR, from the authors' pretrain.sh (code scales it by 192/256)
  --batch_size "$PER_GPU_BATCH" --num_frames 16 --sampling_rate 4
  --opt adamw --opt_betas 0.9 0.95
  --num_workers 10)

if [ -f "$RUN_DIR/EPOCHS.txt" ]; then
  EPOCHS=$(cat "$RUN_DIR/EPOCHS.txt")
  echo "Restarted job: reusing EPOCHS=$EPOCHS and resuming from the latest checkpoint."
else
  # --- Step 1: probe. Measure 5 epochs (from the end of epoch 2 to the end of epoch 7). ---
  PROBE_DIR=$RUN_DIR/probe; mkdir -p "$PROBE_DIR"
  export OUT_DIR=$PROBE_DIR              # node_run.sh writes GPU logs here
  SEC=$(measure_epoch_seconds "$PROBE_DIR/probe.log" 2 7 5 900 "${ARGS[@]}" \
          --warmup_epochs 1 --epochs 50 --save_ckpt_freq 1000 \
          --log_dir "$PROBE_DIR" --output_dir "$PROBE_DIR")
  echo "Measured: $SEC seconds per pretraining epoch"

  # --- Step 2: how many epochs fit? ---
  LEFT=$(time_left_sec)
  if [ "$SEC" -gt 0 ]; then
    EPOCHS=$(( (LEFT - 1800) / SEC ))    # keep 30 minutes spare
  else
    echo "WARNING: could not measure epoch time (see $PROBE_DIR/probe.log). Using 800 epochs."
    EPOCHS=800
  fi
  EPOCHS=$(( EPOCHS / 50 * 50 ))         # round down to a multiple of 50
  [ "$EPOCHS" -gt 3200 ] && EPOCHS=3200  # the paper's full schedule
  [ "$EPOCHS" -lt 50 ] && EPOCHS=50
  echo "$EPOCHS" > "$RUN_DIR/EPOCHS.txt"
  echo "Time left: $((LEFT / 60)) min -> pretraining for $EPOCHS epochs"
fi

# Warm-up: the paper uses 40 epochs. For short runs, use 10% of the epochs instead.
WARMUP=40
[ "$EPOCHS" -lt 400 ] && WARMUP=$(( EPOCHS / 10 ))

# --- Step 3: the real pretraining run ---
export OUT_DIR=$RUN_DIR
launch "${ARGS[@]}" \
  --warmup_epochs "$WARMUP" --epochs "$EPOCHS" --save_ckpt_freq 50 \
  --log_dir "$RUN_DIR" --output_dir "$RUN_DIR" 2>&1 | tee -a "$RUN_DIR/train_stdout.log"
