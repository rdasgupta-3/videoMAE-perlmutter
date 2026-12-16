# Reproducing VideoMAE on UCF-101 on Perlmutter

Course project for **Distributed Deep Learning** (Professor Zhang). Rishita Dasgupta, Sakshini Ganesh, Emma Zafrir, group "The Transformers".


https://github.com/user-attachments/assets/8c7db7f4-8056-4233-959a-3234e30fc8ce



This repository is a fork of the official [VideoMAE](https://github.com/MCG-NJU/VideoMAE) code (Tong et al., NeurIPS 2022).
The authors' original README is kept unchanged in [VIDEOMAE_README.md](VIDEOMAE_README.md).

## Goal

Reproduce the paper's UCF-101 result on NERSC Perlmutter (A100 GPUs, 4 per node) with a fixed budget of 43 node-hours:
ViT-B pretrained with VideoMAE on UCF-101 (3,200 epochs, 75% tube masking), then fine-tuned. **Paper: 91.3% top-1.**

The work comes in three layers, so there are results even if the full reproduction falls short:

| Layer | What | Shows |
|---|---|---|
| 1 | Evaluate the authors' **fine-tuned** model | Our evaluation pipeline matches the paper |
| 2 | Fine-tune the authors' **pretrained** model ourselves | We can reproduce the fine-tuning step |
| 3 | **Pretrain from scratch** → fine-tune → evaluate | Full reproduction |

## What I added: `repro/`

A chain of Slurm jobs that runs without anyone watching. Each training job measures its own speed and picks a number of epochs that fits its time limit.

| File | What it does |
|---|---|
| `common.sh` | Paths (edit once), environment setup, and helpers: speed probe, time left, latest checkpoint |
| `node_run.sh` | Runs once per node: starts `nvidia-smi` GPU logging, then `torchrun` with 4 GPU processes |
| `pretrain.sbatch` | Self-sizing pretraining (paper settings, 192 clips per step) |
| `finetune.sbatch` | Self-sizing fine-tuning (paper settings, 128 clips per step); prints the final top-1 |
| `eval.sbatch` | Test only, 5 segments × 3 crops (the paper's multi-view test) |
| `submit_all.sh` | Submits jobs J1–J5 with dependencies (see below) |
| `final_report.sh` | Collects accuracy, epochs used, GPU utilization and GPU-hours |
| `usage_report.sh`, `gpu_summary.py` | Node-/GPU-hours from `sacct`; GPU utilization from the `nvidia-smi` logs |

**How a job sizes itself.** A short probe run measures the seconds per epoch, including video loading. The job then computes how many epochs fit in the remaining time (keeping 30 min spare for pretraining and 50 min for the final test after fine-tuning), capped at the paper's 3,200 / 100 epochs. It then runs a *complete* schedule of that length, so the learning rate decays properly. That is different from stopping a 3,200-epoch run early. The number is saved in `EPOCHS.txt`. Checkpoints are saved every 50 pretraining / 5 fine-tuning epochs, and a restarted job resumes from the latest one.

**Training settings** are the authors' (`scripts/ucf101/videomae_vit_base_patch16_224_tubemasking_ratio_0.75_epoch_3200/`), with these documented differences: fine-tuning uses PyTorch AMP instead of DeepSpeed; pretraining is capped at 3,200 epochs (the authors' script uses 3,201); checkpoints are saved more often; and runs may be shorter than the paper's if time runs out. Details are in [NOTES.md](NOTES.md).

Earlier in the project I also added `bench.sbatch` and `engine_for_benchmark.py` for short, timed benchmark runs comparing DDP, activation checkpointing, PowerSGD and FSDP (`--strategy`, `--max_steps` in `run_mae_pretraining.py`; off by default).

## Fixes to the original code

1. **PyTorch ≥ 2.6 checkpoint loading.** `torch.load` now defaults to `weights_only=True`, which refuses VideoMAE's own checkpoints because they also store the training `args`. Resuming and fine-tuning from our own checkpoints would have crashed. Fix: `weights_only=False` in `run_class_finetuning.py` (`--finetune`) and `utils.py` (`auto_load_model`). We only load checkpoints we made or the authors' official ones.
2. **Rank detection with `srun` + `torchrun`.** VideoMAE's `utils.init_distributed_mode` reads Slurm's `SLURM_PROCID`/`SLURM_LOCALID`/`SLURM_NTASKS` *before* torchrun's `RANK`/`WORLD_SIZE`/`LOCAL_RANK`. We start one `srun` task per node and `torchrun` starts 4 processes, so every process believed it was "rank 0 of 1 on GPU 0". The GPU log showed GPU 0 at 100% and GPUs 1–3 idle. Fix: `node_run.sh` unsets those three Slurm variables before `torchrun`.
3. **Smaller compatibility fixes** for newer libraries: `torch._six.inf` → `math.inf`, `np.float` → `float`, and an unused NumPy import removed.
4. **No test-set model selection.** For UCF-101, `val.csv` and `test.csv` are the same file, so `checkpoint-best.pth` is chosen by test accuracy. The fallback evaluation uses only the latest *numbered* checkpoint, never `checkpoint-best.pth`.

## GPU monitoring

`node_run.sh` runs `nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5` on every node for the whole job. It writes `gpu_<node>.csv` in the run folder. `gpu_summary.py` turns these into average utilization and peak memory per GPU, and `final_report.sh` prints them for every run.

## How to run (Perlmutter)

1. **Environment:** `module load pytorch/2.13.0`, then once: `pip install --user timm==0.4.12 decord einops tensorboardX fvcore scipy psutil tqdm`.
2. **Data:** UCF-101 videos plus the `train.csv` / `val.csv` / `test.csv` lists (split 1), as described in [DATASET.md](DATASET.md). Download the authors' UCF-101 pretrained and fine-tuned checkpoints from [MODEL_ZOO.md](MODEL_ZOO.md#UCF101).
3. **Paths:** edit the block at the top of `repro/common.sh` (repo, list files, both checkpoints, output folder).
4. **Submit everything** (this uses up to about 42 node-hours on account `m4431_g`):
   ```bash
   cd repro
   EMAIL=<your email> bash submit_all.sh     # shows the plan and asks for confirmation
   ```

   | Job | What | Nodes × time limit | Starts |
   |---|---|---|---|
   | J1 | Eval authors' fine-tuned model (Layer 1) | 1 × 0.5 h (debug) | right away |
   | J2 | Fine-tune authors' pretrained model (Layer 2) | 1 × 4.5 h | right away |
   | J3 | Pretrain from scratch (Layer 3) | 2 × 11 h | right away |
   | J4 | Fine-tune our pretrained model | 2 × 7 h | after J3 ends (`afterany`) |
   | J5 | Eval our fine-tuned model, only if J4 ran out of time | 1 × 0.75 h | after J4 ends |

5. **Check:** `squeue -u $USER`; logs are in `repro/logs/`, run outputs in `$SCRATCH/videomae_runs/`.
6. **Collect results:** `cd repro && bash final_report.sh | tee final_report.txt`.

## Results

All accuracies use the paper's multi-view test: 5 segments × 3 crops on UCF-101 split 1 (3,783 test videos). For UCF-101, `val.csv` and `test.csv` are the same file, so we report the accuracy after the **last** epoch, never `checkpoint-best.pth`.

### Accuracy

| Layer | Model | Pretraining epochs | Fine-tuning epochs | Top-1 | Top-5 | Paper top-1 |
|---|---|---|---|---|---|---|
| 1 | Authors' fine-tuned model, our evaluation | 3,200 (authors) | 100 (authors) | **91.25%** | 98.55% | 91.3% |
| 2 | Authors' pretrained model + our fine-tuning | 3,200 (authors) | 67 | **88.58%** | 98.36% | 91.3% |
| 3 | Our pretraining (`checkpoint-949`) + our fine-tuning | 950 | 100 | **87.42%** | 98.10% | 91.3% |
| 3b | Our longer pretraining (`checkpoint-2149`) + our fine-tuning | 2,150 | 100 | **88.45%** | 98.15% | 91.3% |

Layers 3 and 3b use identical fine-tuning (same settings, 100 epochs, 2 nodes); only the pretraining length differs. Checkpoint numbers count from 0, so `checkpoint-949` is the model after 950 epochs.

### Pretraining: epochs reached, and the hang at epoch 974

The self-sizing job planned **2,200** of the paper's **3,200** epochs (17 s per epoch on 2 nodes). Pretraining reached **2,190 epochs** (last logged epoch 2189). The last saved checkpoint is `checkpoint-2149.pth`, which Layer 3b used.

- **The hang:** the first pretraining job (62395360) stopped after epoch 973. One node's 4 processes never started epoch 974. The other node waited at the gradient all-reduce until NCCL's 10-minute timeout (`OpType=ALLREDUCE ... Timeout(ms)=600000`). There was no Python traceback; the cause looks like a CPU-side stall on one node, possibly in data loading, but this is unconfirmed. Slurm reported COMPLETED because `| tee` hid the exit code, so we added `set -o pipefail` to the scripts.
- **The resume:** job 62436090 resumed from `checkpoint-949.pth` with the same 2,200-epoch learning-rate schedule. It repeated epochs 950–973 and stopped at its time limit after epoch 2189.
- **Hang protection added afterwards:**
  - A watchdog in `repro/common.sh` stops training after 300 s with no output and restarts it up to twice from the newest checkpoint.
  - `srun --kill-on-bad-exit=1` stops all nodes when one fails.
  - No hang happened after this was added.

### GPU usage

From Slurm (`bash repro/usage_report.sh 2026-12-01`): **38.93 node-hours = 155.72 GPU-hours** in total (1 node = 4 A100 40 GB GPUs).

GPU utilization comes from `nvidia-smi` every 5 s on every node (`bash repro/final_report.sh`). "While running" leaves out 0% samples from start-up and shutdown.

| Run | Slurm job(s) | Nodes | Node-hours | GPU-hours | Mean GPU util. (whole job / while running) | Peak GPU memory |
|---|---|---|---|---|---|---|
| Layer 1 eval | 62395653 | 1 | 0.06 | 0.24 | 38.7% / 82.7% | 26.3 GiB |
| Layer 2 fine-tune | 62416465 | 1 | 4.17 | 16.68 | 82.5% / 97.9% | 20.2 GiB |
| Pretraining (both jobs) | 62395360 + 62436090 | 2 | 10.72 + 11.51 = 22.23 | 88.92 | 68.6% / 88.2% | 24.5 GiB |
| Layer 3 fine-tune | 62395362 | 2 | 5.89 | 23.56 | 89.2% / 97.8% | 18.7 GiB |
| Layer 3b fine-tune | 62488065 | 2 | 5.66 | 22.64 | 89.2% / 98.1% | 18.7 GiB |
| Tests, failed runs, benchmarks | 7 small jobs | 1–2 | 0.92 | 3.68 | | |

- **Pretraining whole-job utilization is lower** because of:
  - the ~48-minute hang, when one node's GPUs sat at 0%.
  - the speed probe at the start of the first job.
- **Layer 1:** this is a short evaluation, so start-up time weighs heavily in the whole-job number.

### Scaling benchmark (pretraining, DDP, 24 clips per GPU)

From `results/ddp_1n_b24_real_62417249.json` and `results/ddp_2n_b24_real_62418146.json`. Each run timed 2,485 steps on real UCF-101 data.

| Nodes (GPUs) | Global batch | Mean step time | Throughput | Peak memory per GPU (PyTorch) |
|---|---|---|---|---|
| 1 (4) | 96 | 0.286 s | 335.3 clips/s | 21.18 GB |
| 2 (8) | 192 | 0.334 s | 574.9 clips/s | 21.18 GB |

- **Speed-up 1.71× for 2× the GPUs**, i.e. **85.7% weak-scaling efficiency** (574.9 / (2 × 335.3)).
- The extra 0.048 s per step on 2 nodes comes from all-reduce communication between nodes and from video loading.

### Differences from the paper

1. **Fewer pretraining epochs:** 2,190 reached (2,200 planned) instead of 3,200, to fit the 43 node-hour budget. Layer 3 used 950; Layer 3b used 2,150.
2. **Fewer fine-tuning epochs for Layer 2:** 67 instead of 100. The self-sizing job fit what its 4.5 h limit allowed on 1 node (189 s per epoch).
3. **PyTorch AMP instead of DeepSpeed fp16** for fine-tuning. DeepSpeed 0.19.4 installs, but its FusedAdam optimizer is compiled on first use. The build called the system compiler (GCC 7.5), which rejects the C++ standard PyTorch 2.13 needs:
   `c++: error: unrecognized command line option '-std=c++20'`.
   AMP uses the same fp16 mixed precision with dynamic loss scaling.
4. **Gradient accumulation for Layer 2:** the paper's batch of 128 clips per step comes from 16 clips × 8 GPUs. Layer 2 ran on 1 node (4 GPUs), so it used 16 clips × 4 GPUs × 2 accumulation steps (`update_freq=2`). That gives the same 128 clips per optimizer step. Layers 3 and 3b ran on 2 nodes with `update_freq=1`.

Plots (pretraining loss curve, fine-tuning accuracy per epoch): _TBD_.

## Credit and license

All model, training and evaluation code comes from **VideoMAE** by Zhan Tong, Yibing Song, Jue Wang and Limin Wang (Nanjing University, Tencent AI Lab): <https://github.com/MCG-NJU/VideoMAE>. The authors' pretrained and fine-tuned UCF-101 checkpoints are from their [model zoo](MODEL_ZOO.md). My contributions are the `repro/` job scripts, the benchmark code, and the fixes listed above.

The VideoMAE code is released under the **Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0)** license; see [LICENSE](LICENSE). It may be used for **non-commercial purposes only**. Parts of it are under other licenses ([SlowFast](https://github.com/facebookresearch/SlowFast) and [pytorch-image-models](https://github.com/rwightman/pytorch-image-models): Apache 2.0; [BEiT](https://github.com/microsoft/unilm/tree/master/beit): MIT), as described in [VIDEOMAE_README.md](VIDEOMAE_README.md#-license). This fork is shared under the same terms.

If you use this work, please cite the original paper:

```
@inproceedings{tong2022videomae,
  title={Video{MAE}: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training},
  author={Zhan Tong and Yibing Song and Jue Wang and Limin Wang},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```

## Single-node UCF-101 fine-tuning

[`perlmutter_ucf101/`](perlmutter_ucf101/README.md) provides a self-contained NERSC environment setup, UCF-101 Split 1 data preparation, and debug/production scripts for four-GPU fine-tuning. It complements `repro/`'s multi-stage pretraining, fine-tuning, and evaluation pipeline with a direct fine-tuning workflow.
