#!/bin/bash
# usage_report.sh: list your Slurm jobs and add up node-hours and GPU-hours.
# Run:  bash usage_report.sh               (all jobs since Sept 1, 2026)
#       bash usage_report.sh 2026-11-30    (only jobs since Nov 30)
# Cross-check the total on iris.nersc.gov, which shows what was actually charged.
START=${1:-2026-09-01}

sacct -u "$USER" -S "$START" -X -n -P \
      --format=JobID,JobName,NNodes,ElapsedRaw,State |
awk -F'|' '
  { nh = $3 * $4 / 3600; total += nh
    printf "%-12s %-18s %3s nodes %8.2f node-h  %s\n", $1, $2, $3, nh, $5 }
  END { printf "\nTOTAL: %.2f node-hours = %.2f GPU-hours (4 GPUs per node)\n", total, total * 4 }'
