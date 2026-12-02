#!/bin/bash
# One sbatch file for every VideoMAE benchmark run (term project).
# Each run does MAX_STEPS short training steps and writes one JSON file to results/.
#
# Settings come from environment variables  (default in brackets):
#   STRATEGY       ddp | ckpt | powersgd | fsdp                       [ddp]
#   NODES          number of nodes -- MUST match sbatch --nodes        [allocated nodes]
#   BATCH          clips per GPU per step                              [24, the authors' setting]
#   SYNTHETIC      1 = random tensors, 0 = real UCF-101 videos         [0]
#   MAX_STEPS      training steps to run                               [60]
#   DATA_PATH      path to the UCF-101 train.csv  (needed if SYNTHETIC=0)
#   INIT_FROM      optional: authors' pretrained checkpoint (.pth)
#   POWERSGD_RANK  PowerSGD rank                                       [1]
#   NUM_WORKERS    data-loader worker processes per GPU                [10]
#   EXTRA_ARGS     anything else to pass to run_mae_pretraining.py
#
# Example (run on a Perlmutter login node, from this folder):
#   mkdir -p logs results
#   STRATEGY=ddp NODES=1 BATCH=24 SYNTHETIC=0 MAX_STEPS=20 sbatch --nodes=1 bench.sbatch
# (sbatch passes your shell's environment variables into the job automatically.)
#SBATCH --account=m4431_g
#SBATCH --constraint=gpu
#SBATCH --qos=debug
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --job-name=vmae-bench
#SBATCH --output=logs/bench_%j.out
set -eo pipefail
module load pytorch/2.13.0          # pinned, same as common.sh (your --user packages need 2.13.0)
export PYTHONUNBUFFERED=1   # print progress lines immediately
export OMP_NUM_THREADS=1    # same as the authors' launch script
cd "$SLURM_SUBMIT_DIR"

# ---- read settings (with defaults) ----
STRATEGY=${STRATEGY:-ddp}
NODES=${NODES:-$SLURM_JOB_NUM_NODES}
BATCH=${BATCH:-24}
SYNTHETIC=${SYNTHETIC:-0}
MAX_STEPS=${MAX_STEPS:-60}
POWERSGD_RANK=${POWERSGD_RANK:-1}
NUM_WORKERS=${NUM_WORKERS:-10}
GPUS_PER_NODE=4

if [ "$NODES" != "$SLURM_JOB_NUM_NODES" ]; then
    echo "ERROR: NODES=$NODES but this job has $SLURM_JOB_NUM_NODES node(s). Submit with: sbatch --nodes=\$NODES bench.sbatch"
    exit 1
fi

# ---- data: real videos or synthetic tensors ----
if [ "$SYNTHETIC" = "1" ]; then
    DATA_ARGS="--synthetic_data"
else
    if [ -z "$DATA_PATH" ] || [ ! -f "$DATA_PATH" ]; then
        echo "ERROR: DATA_PATH must point to the UCF-101 train.csv (got '$DATA_PATH')"; exit 1
    fi
    DATA_ARGS="--data_path $DATA_PATH"
fi
INIT_ARGS=""
if [ -n "$INIT_FROM" ]; then INIT_ARGS="--init_from $INIT_FROM"; fi

# ---- check the extra pip packages are installed (one-time: pip install --user ..., see message below) ----
python -c "import timm, decord, einops; assert timm.__version__ == '0.4.12', 'need timm==0.4.12, found ' + timm.__version__" \
    || { echo "ERROR: missing packages. Run: module load pytorch; pip install --user timm==0.4.12 decord einops tensorboardX fvcore scipy psutil tqdm"; exit 1; }

echo "== bench started $(date) on $SLURM_JOB_NODELIST =="
echo "== STRATEGY=$STRATEGY NODES=$NODES GPUS=$((NODES*GPUS_PER_NODE)) BATCH=$BATCH SYNTHETIC=$SYNTHETIC MAX_STEPS=$MAX_STEPS =="
python -c "import torch; print('torch', torch.__version__, '| GPUs on this node:', torch.cuda.device_count())"

# ---- launch: one process per GPU, same srun pattern as the nanoGPT assignments ----
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=${MASTER_PORT:-29500}
mkdir -p results
# Record GPU utilization every 5 s on every node, for the GPU slide (small CSVs, kept in results/).
GPU_DIR=results/gpu_bench_${SLURM_JOB_ID}; mkdir -p "$GPU_DIR"
srun --overlap --nodes=$NODES --ntasks-per-node=1 --gpus-per-node=$GPUS_PER_NODE bash -c \
  "nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > $GPU_DIR/gpu_\$(hostname).csv" &
MONITOR_PID=$!

# Model / optimizer settings below are the authors' UCF-101 settings (scripts/ucf101/.../pretrain.sh).
srun --nodes=$NODES --ntasks=$((NODES*GPUS_PER_NODE)) --ntasks-per-node=$GPUS_PER_NODE --distribution=block \
     --gpus-per-node=$GPUS_PER_NODE --gpu-bind=none -c 32 --cpu-bind=cores --kill-on-bad-exit=1 \
    python run_mae_pretraining.py \
        $DATA_ARGS $INIT_ARGS \
        --strategy $STRATEGY \
        --powersgd_rank $POWERSGD_RANK \
        --max_steps $MAX_STEPS \
        --batch_size $BATCH \
        --num_workers $NUM_WORKERS \
        --results_dir results \
        --mask_type tube \
        --mask_ratio 0.75 \
        --model pretrain_videomae_base_patch16_224 \
        --decoder_depth 4 \
        --lr 3e-4 \
        --num_frames 16 \
        --sampling_rate 4 \
        --opt adamw \
        --opt_betas 0.9 0.95 \
        --warmup_epochs 40 \
        --epochs 3201 \
        --no_auto_resume \
        $EXTRA_ARGS
kill $MONITOR_PID 2>/dev/null || true   # stop the GPU logger (|| true: never fail the job because of the logger)

echo "== bench finished $(date) =="
