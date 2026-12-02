"""
engine_for_benchmark.py -- short, timed benchmark runs of VideoMAE pre-training.

Used only when run_mae_pretraining.py is given --max_steps N (N > 0).
Normal training (no --max_steps) still uses engine_for_pretraining.train_one_epoch, unchanged.

What one benchmark run does:
  1. Runs N training steps. The math of each step (targets, loss, backward, optimizer)
     is copied line-for-line from engine_for_pretraining.train_one_epoch.
  2. Times every step. The first `bench_warmup` steps are ignored (CUDA start-up,
     data-loader workers starting, cuDNN autotuning all make early steps slow).
  3. On rank 0, runs torch.profiler over the last `profile_steps` steps to see how GPU
     time splits between compute kernels and NCCL communication kernels.
  4. Rank 0 writes everything to one JSON file in results/.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from einops import rearrange
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

import utils
from masking_generator import TubeMaskingGenerator


# --------------------------------------------------------------------------------------
# Data sources
# --------------------------------------------------------------------------------------
class SyntheticVideoLoader:
    """Fake data loader: yields the SAME random batch forever, already on the GPU.

    Shapes match the real loader exactly:
      videos:          [batch, 3, num_frames, H, W]  (already "normalized", like real data)
      bool_masked_pos: [batch, num_patches]          (a real tube mask, 75% masked)
    Because nothing is decoded or copied, data loading costs ~0 ms. Comparing a synthetic
    run with a real-data run shows how much time video decoding/loading really costs.
    """

    def __init__(self, batch_size, num_frames, input_size, window_size, mask_ratio, device):
        self.videos = torch.randn(batch_size, 3, num_frames, input_size, input_size, device=device)
        masker = TubeMaskingGenerator(window_size, mask_ratio)
        masks = np.stack([masker() for _ in range(batch_size)])
        self.masks = torch.from_numpy(masks).to(device)

    def __iter__(self):
        while True:
            yield self.videos, self.masks


def endless_batches(data_loader, sampler):
    """Yield batches forever, starting a new epoch whenever the loader runs out.

    With many GPUs an "epoch" of UCF-101 is only a few steps (9,537 clips / 768 clips per
    step = 12 steps on 8 nodes), so a 60-step benchmark can cross several epochs.
    """
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)  # same shuffling behaviour as the original training loop
        for batch in data_loader:
            yield batch
        epoch += 1


# --------------------------------------------------------------------------------------
# Profiler summary
# --------------------------------------------------------------------------------------
def summarize_profile(prof, n_steps):
    """Add up GPU kernel time by type: NCCL communication, memory copies, everything else (compute).

    Note: in DDP, NCCL all-reduce runs at the same time as the backward pass (they overlap),
    so compute + nccl can be more than the wall-clock step time. NCCL time also includes
    time a GPU spends waiting for slower GPUs to reach the same all-reduce.
    """
    from torch.autograd import DeviceType

    totals_us = {"compute": 0.0, "nccl": 0.0, "memcpy": 0.0}
    kernels = []
    for evt in prof.key_averages():
        if evt.device_type != DeviceType.CUDA:
            continue  # only look at things that ran on the GPU
        # The attribute name changed in newer PyTorch versions; try both.
        t_us = getattr(evt, "self_device_time_total", None)
        if t_us is None:
            t_us = evt.self_cuda_time_total
        name = evt.key.lower()
        if "nccl" in name:
            category = "nccl"
        elif "memcpy" in name or "memset" in name:
            category = "memcpy"
        else:
            category = "compute"
        totals_us[category] += t_us
        kernels.append((t_us, evt.key, category))

    kernels.sort(reverse=True)
    per_step_ms = {k: v / 1000.0 / n_steps for k, v in totals_us.items()}
    return {
        "gpu_compute_ms_per_step": per_step_ms["compute"],
        "nccl_ms_per_step": per_step_ms["nccl"],
        "memcpy_ms_per_step": per_step_ms["memcpy"],
        "top_kernels": [
            {"name": n[:120], "category": c, "ms_per_step": t / 1000.0 / n_steps}
            for t, n, c in kernels[:12]
        ],
    }


# --------------------------------------------------------------------------------------
# The benchmark loop
# --------------------------------------------------------------------------------------
def run_benchmark(args, model, data_iter, optimizer, loss_scaler, device,
                  lr_schedule_values, wd_schedule_values, patch_size, normlize_target):
    model.train()
    loss_func = nn.MSELoss()
    rank = utils.get_rank()
    world_size = utils.get_world_size()

    # Decide which steps to profile: the last `profile_steps` steps, but only if there are
    # enough steps left over for warm-up plus at least one normally timed step.
    first_prof_step = None
    if args.profile_steps > 0 and args.max_steps >= args.bench_warmup + args.profile_steps + 1:
        first_prof_step = args.max_steps - args.profile_steps

    step_times, data_waits, losses = [], [], []   # lists of floats, one entry per step
    prof, prof_result = None, None
    prof_wall, prof_data = 0.0, 0.0

    print(f"[bench] {args.max_steps} steps | warm-up {args.bench_warmup} | "
          f"profiling from step {first_prof_step} (rank 0 only)")

    for step in range(args.max_steps):
        is_prof_step = first_prof_step is not None and step >= first_prof_step

        # Start the profiler (rank 0 only) at the first profiled step.
        if rank == 0 and first_prof_step is not None and step == first_prof_step:
            try:
                from torch.profiler import profile, ProfilerActivity
                prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
                prof.start()
            except Exception as e:  # never let the profiler kill a benchmark run
                print(f"[bench] profiler failed to start: {e}")
                prof, prof_result = None, {"error": str(e)}

        t_start = time.perf_counter()

        # ---- 1. get the next batch (time spent here = waiting for data) ----
        videos, bool_masked_pos = next(data_iter)
        t_data = time.perf_counter() - t_start

        # ---- 2. one training step, same math as engine_for_pretraining.train_one_epoch ----
        it = step  # global training iteration
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_schedule_values[it] * param_group["lr_scale"]
            if param_group["weight_decay"] > 0:
                param_group["weight_decay"] = wd_schedule_values[it]

        videos = videos.to(device, non_blocking=True)
        bool_masked_pos = bool_masked_pos.to(device, non_blocking=True).flatten(1).to(torch.bool)

        with torch.no_grad():
            # calculate the predict label
            mean = torch.as_tensor(IMAGENET_DEFAULT_MEAN).to(device)[None, :, None, None, None]
            std = torch.as_tensor(IMAGENET_DEFAULT_STD).to(device)[None, :, None, None, None]
            unnorm_videos = videos * std + mean  # in [0, 1]

            if normlize_target:
                videos_squeeze = rearrange(unnorm_videos, 'b c (t p0) (h p1) (w p2) -> b (t h w) (p0 p1 p2) c', p0=2, p1=patch_size, p2=patch_size)
                videos_norm = (videos_squeeze - videos_squeeze.mean(dim=-2, keepdim=True)
                    ) / (videos_squeeze.var(dim=-2, unbiased=True, keepdim=True).sqrt() + 1e-6)
                videos_patch = rearrange(videos_norm, 'b n p c -> b n (p c)')
            else:
                videos_patch = rearrange(unnorm_videos, 'b c (t p0) (h p1) (w p2) -> b (t h w) (p0 p1 p2 c)', p0=2, p1=patch_size, p2=patch_size)

            B, _, C = videos_patch.shape
            labels = videos_patch[bool_masked_pos].reshape(B, -1, C)

        with torch.cuda.amp.autocast():
            outputs = model(videos, bool_masked_pos)
            loss = loss_func(input=outputs, target=labels)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        optimizer.zero_grad()
        loss_scaler(loss, optimizer, clip_grad=args.clip_grad, parameters=model.parameters())
        torch.cuda.synchronize()  # wait for the GPU to finish so the timer is honest

        t_step = time.perf_counter() - t_start

        # ---- 3. record timings ----
        losses.append(loss_value)
        if is_prof_step:
            prof_wall += t_step
            prof_data += t_data
        elif step >= args.bench_warmup:
            step_times.append(t_step)
            data_waits.append(t_data)

        if step % 10 == 0 or step == args.max_steps - 1:
            print(f"[bench] step {step:4d}  loss {loss_value:.4f}  step {t_step*1000:7.1f} ms  "
                  f"data wait {t_data*1000:7.1f} ms")

    # ---- stop the profiler and summarize it ----
    if prof is not None:
        try:
            prof.stop()
            prof_result = summarize_profile(prof, args.profile_steps)
            prof_result["steps"] = args.profile_steps
            prof_result["wall_ms_per_step"] = prof_wall * 1000.0 / args.profile_steps
            prof_result["data_wait_ms_per_step"] = prof_data * 1000.0 / args.profile_steps
            print("[bench] profile:", json.dumps({k: v for k, v in prof_result.items() if k != "top_kernels"}))
        except Exception as e:
            print(f"[bench] profiler summary failed: {e}")
            prof_result = {"error": str(e)}

    # ---- peak GPU memory on every GPU (collected onto rank 0) ----
    peak_alloc_gb = torch.cuda.max_memory_allocated(device) / 2**30
    peak_reserved_gb = torch.cuda.max_memory_reserved(device) / 2**30
    if args.distributed:
        all_alloc = [None] * world_size
        all_reserved = [None] * world_size
        dist.all_gather_object(all_alloc, peak_alloc_gb)
        dist.all_gather_object(all_reserved, peak_reserved_gb)
    else:
        all_alloc, all_reserved = [peak_alloc_gb], [peak_reserved_gb]

    # ---- rank 0: compute summary numbers and write the JSON file ----
    if rank == 0:
        nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", 1))
        global_batch = args.batch_size * world_size
        if step_times:
            mean_s = float(np.mean(step_times))
            std_s = float(np.std(step_times))
            clips_per_sec = global_batch / mean_s
            mean_data_ms = float(np.mean(data_waits)) * 1000.0
        else:
            print("[bench] WARNING: no timed steps (max_steps too small for warm-up + profiling)")
            mean_s = std_s = clips_per_sec = mean_data_ms = None

        result = {
            "strategy": args.strategy,
            "nodes": nodes,
            "gpus": world_size,
            "per_gpu_batch": args.batch_size,
            "global_batch": global_batch,
            "synthetic_data": bool(args.synthetic_data),
            "max_steps": args.max_steps,
            "warmup_steps_skipped": args.bench_warmup,
            "timed_steps": len(step_times),
            "step_time_mean_s": mean_s,
            "step_time_std_s": std_s,
            "clips_per_sec": clips_per_sec,
            "data_wait_mean_ms": mean_data_ms,
            "peak_mem_allocated_gb_per_gpu": all_alloc,
            "peak_mem_reserved_gb_per_gpu": all_reserved,
            "peak_mem_allocated_gb_max": max(all_alloc),
            "loss_start": float(np.mean(losses[:3])),   # average of first 3 steps (less noisy)
            "loss_end": float(np.mean(losses[-3:])),    # average of last 3 steps
            "losses": [round(x, 5) for x in losses],
            "init_from": args.init_from or None,
            "powersgd_rank": args.powersgd_rank if args.strategy == "powersgd" else None,
            "num_workers": args.num_workers,
            "profile": prof_result,
            "step_times_s": [round(x, 5) for x in step_times],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "torch_version": torch.__version__,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        os.makedirs(args.results_dir, exist_ok=True)
        data_tag = "synth" if args.synthetic_data else "real"
        job = os.environ.get("SLURM_JOB_ID", time.strftime("%H%M%S"))
        fname = f"{args.strategy}_{nodes}n_b{args.batch_size}_{data_tag}_{job}.json"
        path = os.path.join(args.results_dir, fname)
        with open(path, "w") as f:
            json.dump(result, f, indent=2)

        print(f"[bench] mean step {mean_s} s  std {std_s} s  clips/s {clips_per_sec}  "
              f"peak mem (max over GPUs) {max(all_alloc):.2f} GB")
        print(f"[bench] loss start {result['loss_start']:.4f} -> end {result['loss_end']:.4f}")
        print(f"[bench] wrote {path}")

    if args.distributed:
        dist.barrier()  # let every rank finish together
