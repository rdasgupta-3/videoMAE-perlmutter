#!/bin/bash
# finetune.sbatch: fine-tune a pretrained model for action classification, sized to fit the time limit.
# Like pretrain.sbatch, a probe measures one epoch, then it picks how many epochs fit
# (the paper uses 100), keeping 50 minutes spare for the final 5x3-view test.
# The final accuracy is printed at the end ("Top-1") and saved in train_stdout.log.
#
# Settings (passed with --export by submit_all.sh):
#   INIT = pretrained model: a file path, or "latest:<run folder>" for the newest checkpoint in it
#   TAG  = name of the output folder (finetune_<TAG>)
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH -t 07:00:00
#SBATCH -J vmae_finetune
#SBATCH -o logs/%x-%j.out

set -o pipefail   # if training crashes, the job fails too (otherwise tee's success hides it)
source "$SLURM_SUBMIT_DIR/common.sh"

TAG=${TAG:-authors_pretrain}
INIT=$(resolve_latest "${INIT:-$AUTHORS_PRETRAIN_CKPT}")
if [ -z "$INIT" ] || [ ! -f "$INIT" ]; then
  echo "No pretrained model found (INIT=$INIT). Did pretraining save a checkpoint? Stopping."
  exit 1
fi
echo "Fine-tuning from: $INIT"

# Paper: 16 clips/GPU x 8 GPUs = 128 per step.
# 2 nodes (8 GPUs): update_freq 1. 1 node (4 GPUs): update_freq 2 (adds up gradients over 2 steps).
PER_GPU_BATCH=16
UPDATE_FREQ=$((128 / (PER_GPU_BATCH * GPUS)))
if [ "$UPDATE_FREQ" -lt 1 ]; then echo "Use 1 or 2 nodes for fine-tuning"; exit 1; fi

RUN_DIR=$RUNS_DIR/finetune_${TAG}
mkdir -p "$RUN_DIR"
cd "$REPO"

# Settings from the authors' UCF-101 finetune.sh, without DeepSpeed.
ARGS=(run_class_finetuning.py
  --model vit_base_patch16_224
  --data_set UCF101 --nb_classes 101
  --data_path "$LIST_DIR" --finetune "$INIT"
  --batch_size "$PER_GPU_BATCH" --update_freq "$UPDATE_FREQ"
  --input_size 224 --short_side_size 224
  --num_frames 16 --sampling_rate 4 --num_sample 2
  --opt adamw --lr 5e-4 --warmup_lr 1e-8 --min_lr 1e-5 --layer_decay 0.7
  --opt_betas 0.9 0.999 --weight_decay 0.05
  --test_num_segment 5 --test_num_crop 3
  --fc_drop_rate 0.5 --drop_path 0.2
  --use_checkpoint --dist_eval
  --num_workers 10
  $EXTRA_ARGS)                  # optional extra flags, e.g. EXTRA_ARGS=--enable_deepspeed (empty by default)

if [ -f "$RUN_DIR/EPOCHS.txt" ]; then
  EPOCHS=$(cat "$RUN_DIR/EPOCHS.txt")
  echo "Restarted job: reusing EPOCHS=$EPOCHS and resuming from the latest checkpoint."
else
  # Probe: each epoch prints 2 "Total time" lines (training + validation).
  # Measure from the end of epoch 1 (2 lines) to the end of epoch 2 (4 lines).
  PROBE_DIR=$RUN_DIR/probe; mkdir -p "$PROBE_DIR"
  export OUT_DIR=$PROBE_DIR
  SEC=$(measure_epoch_seconds "$PROBE_DIR/probe.log" 2 4 1 1800 "${ARGS[@]}" \
          --epochs 100 --save_ckpt_freq 1000 \
          --log_dir "$PROBE_DIR" --output_dir "$PROBE_DIR")
  echo "Measured: $SEC seconds per fine-tuning epoch (training + validation)"

  LEFT=$(time_left_sec)
  if [ "$SEC" -gt 0 ]; then
    EPOCHS=$(( (LEFT - 3000) / SEC ))    # keep 50 minutes for the final test
  else
    echo "WARNING: could not measure epoch time (see $PROBE_DIR/probe.log). Using 30 epochs."
    EPOCHS=30
  fi
  [ "$EPOCHS" -gt 100 ] && EPOCHS=100    # the paper's schedule
  [ "$EPOCHS" -lt 5 ] && EPOCHS=5
  echo "$EPOCHS" > "$RUN_DIR/EPOCHS.txt"
  echo "Time left: $((LEFT / 60)) min -> fine-tuning for $EPOCHS epochs"
fi

export OUT_DIR=$RUN_DIR
launch "${ARGS[@]}" \
  --epochs "$EPOCHS" --save_ckpt_freq 5 \
  --log_dir "$RUN_DIR" --output_dir "$RUN_DIR" 2>&1 | tee -a "$RUN_DIR/train_stdout.log"
