#!/bin/bash
# node_run.sh: Slurm runs ONE copy of this on EVERY node in the job.
# It does two things on its node:
#   1. records GPU utilization every 5 seconds (for the "GPU utilization" slide)
#   2. starts 4 training processes (one per GPU) with torchrun

GPU_LOG="$OUT_DIR/gpu_$(hostname).csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used \
           --format=csv -l 5 > "$GPU_LOG" &
MONITOR_PID=$!

torchrun --nnodes="$SLURM_NNODES" --nproc_per_node=4 \
         --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d \
         --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
         "$@"
STATUS=$?

kill $MONITOR_PID 2>/dev/null   # stop the GPU monitor when training ends
exit $STATUS
