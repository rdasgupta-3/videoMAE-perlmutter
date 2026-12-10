# Single-node UCF-101 fine-tuning on Perlmutter

These scripts prepare UCF-101 Split 1 and fine-tune the official ViT-B pretrained checkpoint using all four A100 GPUs on one Perlmutter node. The effective training batch is 128 (16 clips per GPU, four GPUs, and `--update_freq 2`).

## Workflow

Run from the repository root on Perlmutter:

1. Create the venv on top of NERSC's native PyTorch installation:
   ```bash
   bash perlmutter_ucf101/setup_env.sh
   ```
2. Download and unpack UCF-101 and its splits, generate the annotation CSVs, and fetch the pretrained checkpoint:
   ```bash
   bash perlmutter_ucf101/prepare_data.sh
   ```
3. Submit the one-epoch, four-GPU verification job:
   ```bash
   cd perlmutter_ucf101
   sbatch debug_ucf101.slurm
   ```
4. After the debug run succeeds, submit the 100-epoch production job:
   ```bash
   sbatch submit_ucf101.slurm
   ```

The scripts use `$SCRATCH/data/UCF101` for videos and splits, `$SCRATCH/data/list_ucf` for `train.csv`, `val.csv`, and `test.csv`, `$SCRATCH/ckpts/checkpoint.pth` for the official pretrained model, and `$SCRATCH/videomae_runs/` for outputs. UCF-101's official test list is used for both validation and testing.

This direct fine-tuning workflow complements [`repro/`](../repro/), which provides the separate multi-stage pretraining, fine-tuning, evaluation, and reporting pipeline.
