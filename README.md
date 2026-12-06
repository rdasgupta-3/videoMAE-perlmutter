# Reproducing VideoMAE on UCF-101 on Perlmutter

Course project for **Distributed Deep Learning** (Professor Zhang). Rishita Dasgupta, Sakshini Ganesh, Emma Zafrir, group "The Transformers".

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

*To be filled in when the jobs finish.*

| Layer | Model | Epochs (pretrain / fine-tune) | Top-1 (5×3 views) | Paper |
|---|---|---|---|---|
| 1 | Authors' fine-tuned | 3200 / 100 (authors) | _TBD_ | 91.3% |
| 2 | Authors' pretrained, our fine-tuning | 3200 (authors) / _TBD_ | _TBD_ | 91.3% |
| 3 | Our pretraining + our fine-tuning | _TBD_ / _TBD_ | _TBD_ | 91.3% |

| Run | Slurm job | Node-hours | GPU-hours | Avg GPU util. | Peak GPU memory |
|---|---|---|---|---|---|
| J1 eval | _TBD_ | | | | |
| J2 fine-tune | _TBD_ | | | | |
| J3 pretrain | _TBD_ | | | | |
| J4 fine-tune | _TBD_ | | | | |
| J5 eval (if run) | _TBD_ | | | | |

Plots: pretraining loss curve and fine-tuning accuracy per epoch: _TBD_.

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
