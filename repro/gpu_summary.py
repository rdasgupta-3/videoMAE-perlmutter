"""gpu_summary.py: average GPU utilization for one run, from the gpu_*.csv files node_run.sh writes.

Run:  python gpu_summary.py $SCRATCH/videomae_runs/pretrain_e3200
"""
import csv
import glob
import os
import sys

run_dir = sys.argv[1]
utils = []      # one number per GPU per 5-second sample, e.g. 87.0 means 87% busy
mems = []       # GPU memory used, in MiB

for path in glob.glob(os.path.join(run_dir, "gpu_*.csv")):
    with open(path) as f:
        reader = csv.reader(f)
        next(reader, None)                      # skip the header line
        for row in reader:
            if len(row) < 4:
                continue
            utils.append(float(row[2].strip().rstrip("%").strip()))    # "87 %" -> 87.0
            mems.append(float(row[3].strip().split()[0]))               # "30123 MiB" -> 30123.0

if not utils:
    sys.exit(f"No GPU samples found in {run_dir}")

# "While running" leaves out samples at 0%, which come from start-up and shutdown.
busy = [u for u in utils if u > 0]
print(f"Samples: {len(utils)}")
print(f"Mean GPU utilization (whole job):        {sum(utils) / len(utils):.1f}%")
print(f"Mean GPU utilization (while running):    {sum(busy) / max(len(busy), 1):.1f}%")
print(f"Peak GPU memory used: {max(mems) / 1024:.1f} GiB of 40 GiB")
