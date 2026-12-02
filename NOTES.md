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
