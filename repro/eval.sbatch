#!/bin/bash
# eval.sbatch: test a FINE-TUNED model only (no training), with 5 segments x 3 crops like the paper.
# Result: "Top-1: ...%" at the end of the log and in eval_stdout.log. Paper: 91.3%.
#
# Settings (passed with --export by submit_all.sh):
#   CKPT = fine-tuned model: a file path, or "latest:<run folder>" for the newest checkpoint in it
#   TAG  = name for the output folder
#   SKIP_IF_DONE = a fine-tuning run folder; if its log already has a final "Top-1", do nothing
#SBATCH -A m4431_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH -t 00:30:00
#SBATCH -J vmae_eval
#SBATCH -o logs/%x-%j.out

set -o pipefail   # if training crashes, the job fails too (otherwise tee's success hides it)
source "$SLURM_SUBMIT_DIR/common.sh"

if [ -n "$SKIP_IF_DONE" ] && grep -q "Top-1" "$RUNS_DIR/$SKIP_IF_DONE/train_stdout.log" 2>/dev/null; then
  echo "Fine-tuning already reported its final accuracy. Nothing to do."
  exit 0
fi

TAG=${TAG:-authors_finetune}
CKPT=$(resolve_latest "${CKPT:-$AUTHORS_FINETUNE_CKPT}")
if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then echo "No checkpoint found (CKPT=$CKPT). Stopping."; exit 1; fi
echo "Evaluating: $CKPT"

export OUT_DIR=$RUNS_DIR/eval_${TAG}
mkdir -p "$OUT_DIR"
cd "$REPO"

launch run_class_finetuning.py \
  --eval \
  --model vit_base_patch16_224 \
  --data_set UCF101 --nb_classes 101 \
  --data_path "$LIST_DIR" --finetune "$CKPT" \
  --log_dir "$OUT_DIR" --output_dir "$OUT_DIR" \
  --batch_size 16 \
  --input_size 224 --short_side_size 224 \
  --num_frames 16 --sampling_rate 4 \
  --test_num_segment 5 --test_num_crop 3 \
  --dist_eval --num_workers 10 2>&1 | tee -a "$OUT_DIR/eval_stdout.log"
