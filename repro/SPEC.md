# SPEC: Reproducing VideoMAE on UCF-101 on Perlmutter (unattended, 43 node-hours)

**Owner:** Rishita Dasgupta (rd1002). Working solo (group "The Transformers")
**Course:** Distributed Deep Learning (Professor Zhang)
**Updated:** Tuesday, Dec 1, 2026 · **Presentation:** Thursday, Dec 3 at the earliest
**Budget:** 43 node-hours left on `m4431_g` (1 node = 4 A100 GPUs)

## 1. Goals

1. **Use as much of the 43 node-hours as possible, on real project work.** The plan uses at most 42.25.
2. **Every job runs without anyone watching** and records GPU utilization with `nvidia-smi`.
3. **Stretch goal:** recreate the paper's result: ViT-B pretrained on UCF-101 (3,200 epochs, 75% tube masking), then fine-tuned → **91.3% top-1**.

The work comes in three layers, so there are results even if the stretch goal falls short:

| Layer | What | Shows |
|---|---|---|
| 1 | Evaluate the authors' **fine-tuned** model | Our evaluation pipeline matches the paper |
| 2 | Fine-tune the authors' **pretrained** model ourselves | We can reproduce the fine-tuning step |
| 3 | **Pretrain from scratch** → fine-tune → evaluate | Full reproduction |

## 2. The job chain (one command submits everything)

`bash submit_all.sh` shows the plan, asks for a yes, then submits:

| Job | What | Nodes × time limit | Max node-h | Starts |
|---|---|---|---|---|
| J1 | Eval authors' fine-tuned model (Layer 1) | 1 × 0.5 h (debug) | 0.5 | right away |
| J2 | Fine-tune authors' pretrained model (Layer 2) | 1 × 5 h | 5 | right away |
| J3 | Pretrain from scratch (Layer 3) | 2 × 11 h | 22 | right away |
| J4 | Fine-tune **our** pretrained model | 2 × 7 h | 14 | after J3 ends |
| J5 | Eval our fine-tuned model, only if J4 ran out of time | 1 × 0.75 h | 0.75 | after J4 ends |
| | **Total maximum** | | **42.25** | |

A job that finishes early uses less than its maximum. The dependencies use `afterany`, so J4 still runs if J3 hits its time limit, starting from J3's latest checkpoint.

### How the jobs size themselves (why no monitoring is needed)
- **Speed probe:** each training job first runs a few epochs to measure how long one epoch really takes on its nodes, including video loading. Then it stops the probe.
- **Fit the time:** it computes how many epochs fit in the remaining time (pretraining keeps 30 min spare; fine-tuning keeps 50 min for the final test), capped at the paper's 3,200 / 100. The number is saved in `EPOCHS.txt`.
- **Complete schedule:** the real run uses that many epochs, so the learning-rate schedule finishes properly. Choosing fewer epochs is not the same as stopping a 3,200-epoch run early.
- **Safety:** checkpoints are saved every 50 pretraining epochs and every 5 fine-tuning epochs. A restarted job reuses `EPOCHS.txt` and resumes from the latest checkpoint.
- **Fallbacks:** if J3 doesn't finish, J4 fine-tunes from its latest checkpoint. If J4 doesn't reach its final test, J5 tests its latest checkpoint.

**Expected result at about 0.27 s/step:** about 2,800–3,200 pretraining epochs, close to the paper's full schedule. At slower speeds, fewer epochs. Report the actual number honestly in the slides.

## 3. Files (`repro/` in the repo)

| File | What it does |
|---|---|
| `common.sh` | **Edit the 6 paths at the top once.** Shared setup plus helpers: speed probe, time left, latest checkpoint. |
| `node_run.sh` | Runs on each node: `nvidia-smi` GPU logging every 5 s + torchrun with 4 GPU processes |
| `pretrain.sbatch` | Self-sizing pretraining (paper settings, 192 clips per step) |
| `finetune.sbatch` | Self-sizing fine-tuning (paper settings, 128 clips per step); prints the final top-1 |
| `eval.sbatch` | Test-only, 5 segments × 3 crops |
| `submit_all.sh` | Submits J1–J5 with dependencies; optional email notifications |
| `final_report.sh` | Collects accuracies, epochs used, GPU utilization and GPU hours for the slides |
| `usage_report.sh`, `gpu_summary.py` | Node-hours/GPU-hours from `sacct`; GPU utilization from the `nvidia-smi` logs |

## 4. Steps

**Once, before submitting** (about 15 minutes, in a terminal on Perlmutter):
1. Put `repro/` in the VideoMAE repo and `CLAUDE.md` in the main folder of the repo.
2. Edit the paths at the top of `common.sh`, then `chmod +x *.sh`.
3. Quick checks:
   - `ls $SCRATCH/data/list_ucf $SCRATCH/ckpts` (or your own paths): the list files and both checkpoints exist.
   - `source $HOME/videomae-env/bin/activate && python -c "import torch, timm, decord; print(torch.__file__)"`: the path should be NERSC's PyTorch, not the venv.
   - Ask Claude Code to compare the settings in `pretrain.sbatch` and `finetune.sbatch` with the authors' UCF-101 `pretrain.sh` and `finetune.sh`.
4. Check the hours you have left on iris.nersc.gov (project m4431, your user row). You need at least 42.25.

**Submit:** `cd repro && EMAIL=<your email> bash submit_all.sh`. Answer `y`.

**While you're away:** nothing to do. With `EMAIL` set, Slurm emails you when each job ends or fails. To check anyway: `squeue -u $USER`.

**When everything is done:** `bash final_report.sh | tee final_report.txt`. That gives you the numbers for the slides.

**If something fails early** (an email arrives within minutes): open `logs/<job name>-<id>.out`, fix the problem (often a path in `common.sh`), and resubmit just that job. Failures in the first minutes use almost no hours.

## 5. Timeline

| When | What |
|---|---|
| Tue night / Wed morning | Setup checks, then `submit_all.sh` as early as possible. J1 finishes within about an hour. |
| Wed | J2 and J3 run, then J4 starts automatically. Meanwhile: `NOTES.md`, slide draft with Layer 1 results. |
| Wed night / Thu morning | J4 (and J5 if needed) finish. Run `final_report.sh`, add the numbers and plots to the slides. |
| Thu | Present. If results aren't in yet: Layers 1–2 finished, Layer 3 in progress with its loss curve so far. |

**Queue risk:** 2-node 11-hour jobs can wait several hours in `regular`. Submitting early matters more than anything else.

## 6. Outputs for the presentation

From `final_report.sh` and the run folders in `$SCRATCH/videomae_runs/`:
1. Accuracy: paper 91.3% vs. Layer 1, 2 and 3
2. Epochs actually used vs. the paper (3,200 / 100)
3. Pretraining loss curve (`pretrain_main/log.txt`) and fine-tuning accuracy per epoch (`finetune_*/log.txt`). Claude Code writes `plot_results.py` from these, with large fonts.
4. GPU utilization and peak memory per run (`nvidia-smi` logs)
5. Exact node-hours and GPU-hours (`sacct`, cross-checked on Iris)

## 7. Presentation (15 minutes, Claude Slides, large readable text)

1. Title · 2. VideoMAE recap · 3. Goal: reproduce 91.3% · 4. Progress since the midterm · 5. Setup (Perlmutter, A100s, paper settings, self-sizing unattended jobs) · 6. Layer 1 · 7. Layer 2 · 8. Layer 3 loss curve + accuracy · 9. Accuracy vs. paper · 10. GPU hours (exact) and utilization · 11. Completed as expected? Gaps and reasons · 12. Lessons, including using a coding agent on Perlmutter

## 8. Learning notes (`NOTES.md`, for Q&A)

Plain-language explanations: VideoMAE and tube masking (75% for UCF-101) · pretraining vs. fine-tuning · DDP, torchrun and srun in our scripts · why total batch sizes are fixed (192 / 128) and how the learning rate scales · gradient accumulation (`update_freq`) · activation checkpointing · multi-view testing · why fewer epochs means a full shorter schedule rather than stopping early · checkpoints and auto-resume · node-hours, GPU-hours and GPU utilization · five likely Q&A questions with answers.

## 9. Rules for Claude Code

See `CLAUDE.md`.

## 10. Definition of done

- [ ] J1–J5 submitted and finished (or failures explained)
- [ ] Accuracy for each layer, and the epochs actually used, recorded
- [ ] Exact node-hours/GPU-hours and GPU utilization for every big run
- [ ] Plots, README (goal, how to run, results, credit to VideoMAE), `NOTES.md`, `AI_USAGE.md`
- [ ] Repo public, with no data or checkpoints committed
- [ ] Slides done and rehearsed within 15 minutes
