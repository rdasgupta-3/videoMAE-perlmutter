#!/usr/bin/env bash
#SBATCH --account=m4431_g
#SBATCH -C gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH -q regular
#SBATCH -t 03:00:00
#SBATCH -J ucf101-finetune
#SBATCH --output=ucf101-finetune-%j.out

set -euo pipefail

module load pytorch
source "$HOME/venv_videomae/bin/activate"
export PYTHONPATH="$HOME/venv_videomae/lib/python3.12/site-packages:${PYTHONPATH:-}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

REPO_ROOT="$(cd "${SLURM_SUBMIT_DIR}/.." && pwd)"
DATA_DIR="$SCRATCH/data/list_ucf"
CHECKPOINT="$SCRATCH/ckpts/checkpoint.pth"
OUTPUT_DIR="$SCRATCH/videomae_runs/ucf101_finetune_100ep"

test -f "$REPO_ROOT/run_class_finetuning.py"
test -f "$DATA_DIR/train.csv"
test -f "$DATA_DIR/val.csv"
test -f "$DATA_DIR/test.csv"
test -s "$CHECKPOINT"
mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT"

srun --ntasks=1 --nodes=1 --cpus-per-task=128 \
  python -m torch.distributed.run --nproc_per_node=4 \
  run_class_finetuning.py \
  --model vit_base_patch16_224 \
  --data_path "$DATA_DIR" \
  --finetune "$CHECKPOINT" \
  --log_dir "$OUTPUT_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --data_set UCF101 \
  --nb_classes 101 \
  --batch_size 16 \
  --update_freq 2 \
  --epochs 100 \
  --input_size 224 \
  --short_side_size 224 \
  --save_ckpt_freq 5 \
  --num_frames 16 \
  --sampling_rate 4 \
  --num_sample 2 \
  --opt adamw \
  --lr 5e-4 \
  --warmup_lr 1e-8 \
  --min_lr 1e-5 \
  --layer_decay 0.7 \
  --opt_betas 0.9 0.999 \
  --weight_decay 0.05 \
  --test_num_segment 5 \
  --test_num_crop 3 \
  --fc_drop_rate 0.5 \
  --drop_path 0.2 \
  --use_checkpoint \
  --auto_resume \
  --dist_eval
