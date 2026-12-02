# NOTES: findings, results and decisions

## 2026-12-01: setup checks (SPEC §4)

**Paths (set in `repro/common.sh`):**
- Repo: `$PSCRATCH/VideoMAE`
- List files: `$SCRATCH/data/ucf101/{train,val,test}.csv`. UCF-101 split 1: 9,537 train clips, 3,783 test clips, 101 classes (labels 0–100). `val.csv` is identical to `test.csv`, the same setup as the authors' UCF-101 lists. Every video path in the lists exists.
- Authors' checkpoints: `$SCRATCH/checkpoints/ucf101_pretrain_authors.pth` (377 MB = 94.2M params × 4 bytes, fp32) and `ucf101_finetune_authors.pth` (173 MB = 86.3M params × 2 bytes, fp16).

**Python environment: no venv.**
- We use NERSC's module `pytorch/2.13.0` (torch 2.13.0+cu130), plus packages installed with `pip install --user` (timm 0.4.12, decord, einops, ...). Those packages live in `~/.local/perlmutter/pytorch2.13.0/`.
- The module version is pinned in `common.sh`. The `--user` folder is specific to each PyTorch version, so if NERSC changed the default `pytorch` module, timm and decord would disappear.

**Comparison with the authors' `scripts/ucf101/..._epoch_3200/pretrain.sh` and `finetune.sh`:**
- **Fixed:** `pretrain.sbatch` did not pass `--lr 3e-4`, so it would have used the code's default of 1.5e-4, half the paper's value. Added `--lr 3e-4`. The code multiplies it by total batch / 256 = 192/256, so the real learning rate is 2.25e-4.
- **Kept on purpose (differences from the authors):**
  - Pretraining epochs: capped at 3200 (the paper's number) instead of the authors' `--epochs 3201`. One epoch makes no measurable difference.
  - Checkpoints are saved more often (every 50 pretraining epochs and every 5 fine-tuning epochs). This is for safety and doesn't change training.
  - If fewer than 400 pretraining epochs fit, warm-up is 10% of the epochs instead of 40 epochs. This is not expected at our speed.
  - Fine-tuning runs **without DeepSpeed**. The authors use DeepSpeed in full fp16; we use PyTorch AMP (automatic mixed precision). The optimizer (AdamW with the same settings) and the total batch of 128 clips are the same. We chose AMP to avoid adding an untested component to unattended jobs.
  - Total batch sizes match the paper: 192 (pretraining) and 128 (fine-tuning). Only how they're split across GPUs differs (`update_freq` on 1 node).
- Our local edits to the authors' Python files only add benchmark options that are off by default, plus two compatibility fixes (`torch._six`, `np.float`). The default training behavior is unchanged.

**Two bugs found and fixed before submitting (checks of `finetune.sbatch` and `eval.sbatch`):**
- **A. Our own checkpoints couldn't be loaded.** Since PyTorch 2.6, `torch.load` by default only accepts files that contain nothing but weights. VideoMAE's `save_model` also stores `args`, so loading failed with `UnpicklingError`. J4 (fine-tuning our pretrained model), J5, and every auto-resume would have crashed at the start. The authors' two checkpoints contain only weights and load fine, which is why we hadn't noticed. Fix: `weights_only=False` in `run_class_finetuning.py` (`--finetune`) and `utils.py` (`auto_load_model`). We trust these files because we made them. Tested on CPU: save like `save_model`, then load through both patched paths. The weights, epoch and optimizer state came back correctly, and plain `torch.load` still fails, as expected.
- **B. J5 would have tested `checkpoint-best.pth`.** Fine-tuning saves a "best" checkpoint, chosen by accuracy on `val.csv`, and for UCF-101 `val.csv` is the same file as `test.csv`. `resolve_latest` sorted that file last, so J5 would have reported a model chosen by its test score, which makes the accuracy look better than it is. Fix: `resolve_latest` now only looks at numbered checkpoints (`checkpoint-[0-9]*.pth`).
- `eval.sbatch` matches the authors' test settings (16×4 frames, 224 px, 5 segments × 3 crops). The flags it leaves out only matter during training.

## 2026-12-01: job chain submitted (from a second terminal, 21:20)

| Job | Slurm ID | What | Nodes × limit | Depends on |
|---|---|---|---|---|
| J1 | 62395357 | Eval authors' fine-tuned model (Layer 1) | 1 × 0:30 (debug) | none (started 21:21) |
| J2 | 62395358 | Fine-tune authors' pretrained model (Layer 2) | 1 × 5:00 | none |
| J3 | 62395360 | Pretrain from scratch (Layer 3) | 2 × 11:00 | none |
| J4 | 62395362 | Fine-tune our pretrained model | 2 × 7:00 | afterany J3 |
| J5 | 62395364 | Eval our fine-tuned model (if J4 timed out) | 1 × 0:45 | afterany J4 |

**Problem found in J1's log (21:2x): the 4 processes don't split the work.** All four print `distributed init (rank 0) ... gpu 0` and `world_size=1`, so each one runs the full test set (3,547 steps) on GPU 0. The ETA is about 52 min against a 30-min limit.
- Cause: VideoMAE's `utils.init_distributed_mode` checks `SLURM_PROCID` *before* torchrun's `RANK`/`WORLD_SIZE`. `node_run.sh` runs under `srun` with one task per node, so every torchrun child sees `SLURM_PROCID=0` (node 1: 1), `SLURM_LOCALID=0` and `SLURM_NTASKS=1` (2 on 2 nodes), and those overwrite torchrun's correct values.
- Effect: all jobs are affected (J2: 4 copies of 1-GPU training on one GPU; J3/J4: 8 processes claiming only ranks 0/1, which probably crashes or hangs).
- Status and fix: see the next entry.

## 2026-12-01: fix for the rank problem and new J1
- Held J2–J5 (`scontrol hold`). Cancelled the old J1 62395357 after 4 min 13 s (about 0.07 node-h). Its GPU log confirms the bug: GPU 0 at 100%, GPUs 1–3 at 0% (5 MiB).
- Fix in `repro/node_run.sh`: `unset SLURM_PROCID SLURM_LOCALID SLURM_NTASKS` just before `torchrun`. VideoMAE then uses torchrun's `RANK`/`WORLD_SIZE`/`LOCAL_RANK`. The authors' code is unchanged. Held jobs read `node_run.sh` from disk when they start, so they pick up the fix without being resubmitted.
- J2 62395358 time limit lowered from 5:00 to **4:30** (it sizes its epochs to the time it has).
- **New J1: 62395653** (1 node × 0:30, debug). This is the test of the fix: expect ranks 0–3 on GPUs 0–3 and about 887 test steps per process.
- Maximum total now: 0.07 (old J1) + 0.5 + 4.5 + 22 + 14 + 0.75 = **41.82 node-h**.
- J1 62395653 shows 887 test steps per process, so the rank fix works. Released J2–J5 (`scontrol release`). Dependencies kept: J4 afterany J3, J5 afterany J4.

## 2026-12-02: Layer 1 result, J2 crash, fixes
- **Layer 1 (J1 62395653): 91.25% top-1, 98.55% top-5** (paper 91.3%). 4 GPUs × 887 steps, test pass 2 min 54 s, whole job 3 min 45 s (0.06 node-h). Our evaluation pipeline matches the paper.
- **J2 62395358 crashed in 1 min 49 s but Slurm said COMPLETED.** Error on the first backward pass (probe and real run):
  `RuntimeError: Expected to mark a variable ready only once ... blocks.11.mlp.fc2.weight has been marked as ready twice`.
  - Cause: `--use_checkpoint` uses PyTorch's *reentrant* activation checkpointing (`checkpoint.checkpoint(blk, x)` in `modeling_finetune.py`), which runs a nested backward pass. Without DeepSpeed, fine-tuning wraps the model in DDP with `find_unused_parameters=True`, so DDP's "gradient ready" hooks fired twice. The authors used DeepSpeed (no PyTorch DDP), so they never hit it. Pretraining (J3) isn't affected: no `--use_checkpoint`, and `find_unused_parameters=False`.
  - Fix: `checkpoint.checkpoint(blk, x, use_reentrant=False)`. Same computation and memory savings; works with DDP.
  - Why it looked COMPLETED: `launch ... | tee` returns tee's exit code (0). Fix: `set -o pipefail` in `pretrain/finetune/eval.sbatch` (only for jobs submitted from now on; queued J3–J5 keep their old copies). The crashed probe also made the script fall back to 30 epochs and write `EPOCHS.txt = 30`.
- `usage_report.sh` with its default start date (Sept 1) fails on this `sacct` ("Too wide of a date range"). Use `bash usage_report.sh 2026-12-01`.
- Usage at 2026-12-02: **0.16 node-h used** (old J1 0.07, J2 crash 0.03, J1 0.06). Smoke test of the fix: job 62416259 (1 node, debug, TAG=smoke).
