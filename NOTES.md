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
- **J2 resubmitted as 62416465** (1 × 4:30). The crashed run's folder was moved to `finetune_authors_pretrain_crashed_62395358`, so the new J2 runs its own probe. Smoke test of the fix (62416259): 21 training steps, no errors, about 1.5–2.2 s/step on 1 node.
- **J3 62395360 started 04:38** on 2 nodes. Probe: about 16–17 s/epoch (49 steps × 0.34 s/step; the spec assumed 0.27). Peak lr 2.2e-4 confirms the `--lr 3e-4` fix. Expect about 2,100–2,250 epochs, not 3,200.
- **DeepSpeed test (62416496, 1 node, debug): FAILED after 3 min 32 s, 0.06 node-h.** DeepSpeed 0.19.4 imports, but FusedAdam is not prebuilt and its JIT build failed: `c++: error: unrecognized command line option '-std=c++20'`. `c++` is the system GCC 7.5; the module's `g++` is GCC 13.2, so `CXX=g++` would probably fix it (untested). DeepSpeed also saves checkpoints as folders (`checkpoint-N/`), which our `eval.sbatch`/`resolve_latest` (`.pth` files) can't read. Decision pending; recommendation: keep AMP for J4.
- `pipefail` works: test B correctly ended as FAILED (exit 1) instead of COMPLETED.

## Course concepts used
Every number below comes from our own logs, files or Slurm jobs. Run folders are in `$SCRATCH/videomae_runs/`; Slurm logs are in `repro/logs/`.

| Concept | What we did / saw | Evidence (file, log or job) |
|---|---|---|
| **DDP and NCCL all-reduce** | Every GPU holds a full model copy; after the backward pass, DDP averages the gradients across GPUs with an NCCL all-reduce. Pretraining wraps the model in DDP with `find_unused_parameters=False`, fine-tuning with `find_unused_parameters=True`. In the midterm 1-node benchmark, the profiler measured the all-reduce kernel (`ncclDevKernel_AllReduce_Sum_f32_RING_LL`) at **27.7 ms per step** out of a **281.7 ms** step. All our jobs print `NCCL version 2.29.7+cuda13.2`. | `run_mae_pretraining.py:303`, `run_class_finetuning.py:441`; `results/ddp_1n_b24_real_61863480.json` (`profile.top_kernels`, job 61863480); NCCL line in `repro/logs/*.out` |
| **Multi-node launch: srun + torchrun** | `srun` starts one `node_run.sh` per node; each runs `torchrun --nproc_per_node=4` with a c10d rendezvous at the first node (`MASTER_ADDR:29500`). J3 runs on 2 nodes (`nid001236`, `nid001657`) with `world_size=8`. | `repro/common.sh` (`SRUN_CMD`, `MASTER_ADDR`), `repro/node_run.sh`; J3 62395360: `pretrain_main/train_stdout.log` (`world_size=8`), `pretrain_main/probe/gpu_nid001236.csv`, `gpu_nid001657.csv` |
| **Ranks and world size** (Slurm-vs-torchrun bug) | VideoMAE's `init_distributed_mode` read `SLURM_PROCID/SLURM_LOCALID/SLURM_NTASKS` before torchrun's `RANK/WORLD_SIZE/LOCAL_RANK`, so all 4 processes became "rank 0 of 1, GPU 0" and each ran the **whole** test set: **3,547 steps** (56,745 views / 16). nvidia-smi: GPU 0 mean 55.4%, peak 26,939 MiB; GPUs 1–3 0.0%, 5 MiB. Fix: `unset` those Slurm variables in `node_run.sh`. Afterwards: ranks 0–3, **887 steps** per process (56,745 / 4 / 16), all 4 GPUs at 65–68% mean, 6,895 MiB each; test pass 2 min 54 s; **91.25% top-1** (paper 91.3%). | Broken: J1 62395357, `eval_authors_finetune/gpu_nid001333.csv`, `repro/logs/vmae_eval-62395357.out`. Fixed: J1 62395653, `gpu_nid002456.csv`, `repro/logs/vmae_eval-62395653.out`; `utils.py:258` |
| **Global batch size and LR scaling** | Global batch is fixed to the paper's value; the per-GPU batch is derived from it. Pretraining: 192 = 24 per GPU × 8 GPUs. The code scales lr by global batch / 256: 3e-4 × 192/256 = **2.25e-4** (`LR = 0.00022500`, peak `lr: 0.000225` in the probe). We found and fixed a missing `--lr 3e-4` (the default 1.5e-4 would have halved it). Steps per epoch = 9,537 / 192 = **49**. Fine-tuning: 5e-4 × 128/256 = 2.5e-4. | `repro/pretrain.sbatch` (`TOTAL_BATCH=192`), `run_mae_pretraining.py:247`; J3 `pretrain_main/train_stdout.log` (`Batch size = 192`), `pretrain_main/probe/probe.log` |
| **Gradient accumulation** (`update_freq`) | Fine-tuning needs 128 clips per optimizer step. On 1 node (4 GPUs × 16) we add up gradients over 2 micro-batches: `update_freq=2`, `world_size=4`, `batch_size=16`. On 2 nodes, `update_freq=1`. Each GPU's data loader has 9,537 / (4 × 16) = **149** micro-batches per epoch. | `repro/finetune.sbatch` (`UPDATE_FREQ`); J2 62395358 Namespace in `repro/logs/vmae_finetune-62395358.out`; smoke 62416259 (`Epoch: [0] [ 10/149]`) |
| **Activation checkpointing with DDP** (J2 crash and fix) | `--use_checkpoint` recomputes each block in the backward pass to save memory. The *reentrant* version runs a nested backward that fired DDP's gradient hooks twice: `RuntimeError: Expected to mark a variable ready only once ... blocks.11.mlp.fc2.weight has been marked as ready twice`. J2 died after 1 min 49 s but showed COMPLETED (hidden by `| tee`). Fix: `use_reentrant=False`, plus `set -o pipefail`. Smoke test after the fix: 21 steps, 0 errors; peak 19.7 GiB per GPU in the probe. | J2 62395358: `finetune_authors_pretrain_crashed_62395358/probe/probe.log`; `modeling_finetune.py:271`; smoke 62416259: `finetune_smoke/probe/probe.log` |
| **Mixed precision** | AMP (`torch.cuda.amp.autocast` + `GradScaler`) for fine-tuning; the authors used DeepSpeed fp16. Dynamic loss scaling seen in the logs: in the fine-tuning smoke test, `loss_scale` started at 65,536, overflow steps (`grad_norm ... (inf)`) lowered it to 16,384 by step 10. In J3's probe, `loss_scale` stayed at 65,536. | smoke 62416259 `finetune_smoke/probe/probe.log`; J3 `pretrain_main/probe/probe.log`; `engine_for_finetuning.py:66–67` |
| **Scaling and GPU utilization** | nvidia-smi every 5 s on every node. J3 (2 nodes): 17 s/epoch (49 steps × ~0.34 s/it), mean GPU utilization 88.3% while running, peak 24.5 GiB; it chose **2,200** of the paper's 3,200 epochs to fit 11 h. Midterm 1-node benchmark (4 GPUs, 24/GPU): 0.282 s/step, 340.8 clips/s, 21.2 GB peak. **1- and 2-node scaling runs: results to be added** (jobs 62417249 and the 2-node run). | J3 62395360: `pretrain_main/EPOCHS.txt`, `repro/logs/vmae_pretrain-62395360.out` (`Measured: 17 seconds`), `gpu_summary.py` on `pretrain_main/`; `results/ddp_1n_b24_real_61863480.json`; `bench.sbatch`, `results/gpu_bench_<job>/` |
| **DeepSpeed build failure** | DeepSpeed 0.19.4 imports, but its FusedAdam optimizer is compiled on first use. The build called the system `c++` (GCC 7.5), which rejects `-std=c++20` (needed by PyTorch 2.13): `c++: error: unrecognized command line option '-std=c++20'`. Failed after 3 min 32 s (0.06 node-h); `pipefail` correctly marked it FAILED. Decision: keep AMP for J4. | Test B 62416496: `finetune_smoke_ds/probe/probe.log`, `repro/logs/vmae_smoke_ds-62416496.out` |
