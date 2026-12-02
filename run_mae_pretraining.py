import argparse
import datetime
import numpy as np
import time
import torch
import torch.backends.cudnn as cudnn
import json
import os
from pathlib import Path
from timm.models import create_model
from optim_factory import create_optimizer
from datasets import build_pretraining_dataset
from engine_for_pretraining import train_one_epoch
from utils import NativeScalerWithGradNormCount as NativeScaler
import utils
import modeling_pretrain
import functools
from engine_for_benchmark import SyntheticVideoLoader, endless_batches, run_benchmark


def get_args():
    parser = argparse.ArgumentParser('VideoMAE pre-training script', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--epochs', default=800, type=int)
    parser.add_argument('--save_ckpt_freq', default=50, type=int)

    # Model parameters
    parser.add_argument('--model', default='pretrain_videomae_base_patch16_224', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--decoder_depth', default=4, type=int,
                        help='depth of decoder')

    parser.add_argument('--mask_type', default='tube', choices=['random', 'tube'],
                        type=str, help='masked strategy of video tokens/patches')

    parser.add_argument('--mask_ratio', default=0.75, type=float,
                        help='ratio of the visual tokens/patches need be masked')

    parser.add_argument('--input_size', default=224, type=int,
                        help='videos input size for backbone')

    parser.add_argument('--drop_path', type=float, default=0.0, metavar='PCT',
                        help='Drop path rate (default: 0.1)')
                        
    parser.add_argument('--normlize_target', default=True, type=bool,
                        help='normalized the target patch pixels')

    # Optimizer parameters
    parser.add_argument('--opt', default='adamw', type=str, metavar='OPTIMIZER',
                        help='Optimizer (default: "adamw"')
    parser.add_argument('--opt_eps', default=1e-8, type=float, metavar='EPSILON',
                        help='Optimizer Epsilon (default: 1e-8)')
    parser.add_argument('--opt_betas', default=None, type=float, nargs='+', metavar='BETA',
                        help='Optimizer Betas (default: None, use opt default)')
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')
    parser.add_argument('--weight_decay_end', type=float, default=None, help="""Final value of the
        weight decay. We use a cosine schedule for WD. 
        (Set the same value with args.weight_decay to keep weight decay no change)""")

    parser.add_argument('--lr', type=float, default=1.5e-4, metavar='LR',
                        help='learning rate (default: 1.5e-4)')
    parser.add_argument('--warmup_lr', type=float, default=1e-6, metavar='LR',
                        help='warmup learning rate (default: 1e-6)')
    parser.add_argument('--min_lr', type=float, default=1e-5, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0 (1e-5)')

    parser.add_argument('--warmup_epochs', type=int, default=40, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--warmup_steps', type=int, default=-1, metavar='N',
                        help='epochs to warmup LR, if scheduler supports')
    parser.add_argument('--use_checkpoint', action='store_true')
    parser.set_defaults(use_checkpoint=False)

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=0.0, metavar='PCT',
                        help='Color jitter factor (default: 0.4)')
    parser.add_argument('--train_interpolation', type=str, default='bicubic',
                        help='Training interpolation (random, bilinear, bicubic default: "bicubic")')

    # Dataset parameters
    parser.add_argument('--data_path', default='/path/to/list_kinetics-400', type=str,
                        help='dataset path')
    parser.add_argument('--imagenet_default_mean_and_std', default=True, action='store_true')
    parser.add_argument('--num_frames', type=int, default= 16)
    parser.add_argument('--sampling_rate', type=int, default= 4)
    parser.add_argument('--output_dir', default='',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default=None,
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--auto_resume', action='store_true')
    parser.add_argument('--no_auto_resume', action='store_false', dest='auto_resume')
    parser.set_defaults(auto_resume=True)

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem',
                        help='')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    # ---- benchmark / parallelism-strategy options (term project) ----
    # Defaults keep the original behaviour: plain DDP, normal epoch-based training.
    parser.add_argument('--strategy', default='ddp', choices=['ddp', 'ckpt', 'powersgd', 'fsdp'],
                        help='ddp: baseline | ckpt: DDP + activation checkpointing | '
                             'powersgd: DDP + PowerSGD gradient compression | fsdp: fully sharded data parallel')
    parser.add_argument('--powersgd_rank', default=1, type=int,
                        help='matrix rank used by PowerSGD (higher = less compression)')
    parser.add_argument('--max_steps', default=0, type=int,
                        help='if > 0: benchmark mode, run this many steps then stop (no checkpoints saved)')
    parser.add_argument('--synthetic_data', action='store_true',
                        help='benchmark with random tensors instead of decoding videos')
    parser.add_argument('--synthetic_num_clips', default=9537, type=int,
                        help='dataset size assumed for the LR schedule with synthetic data (UCF-101 split 1 train)')
    parser.add_argument('--init_from', default='', type=str,
                        help='load model weights (only) from this checkpoint before training')
    parser.add_argument('--bench_warmup', default=10, type=int,
                        help='benchmark mode: ignore this many first steps when timing')
    parser.add_argument('--profile_steps', default=5, type=int,
                        help='benchmark mode: run torch.profiler on this many final steps (0 = off)')
    parser.add_argument('--results_dir', default='results', type=str,
                        help='benchmark mode: folder for the JSON result file')

    return parser.parse_args()


def get_model(args):
    print(f"Creating model: {args.model}")
    model = create_model(
        args.model,
        pretrained=False,
        drop_path_rate=args.drop_path,
        drop_block_rate=None,
        decoder_depth=args.decoder_depth,
        use_checkpoint=args.use_checkpoint
    )
    return model


def main(args):
    utils.init_distributed_mode(args)

    # ---- sanity-check the benchmark/strategy flags ----
    if args.strategy in ('powersgd', 'fsdp') and not args.distributed:
        raise SystemExit(f"--strategy {args.strategy} needs more than one process (launch with srun/torchrun)")
    if (args.strategy == 'fsdp' or args.synthetic_data) and args.max_steps <= 0:
        # FSDP checkpoint saving and synthetic data are only supported for short benchmark runs.
        raise SystemExit("--strategy fsdp and --synthetic_data are only supported together with --max_steps")
    if args.strategy == 'ckpt':
        # Activation checkpointing: the model already supports it. Each transformer block's
        # activations are thrown away after the forward pass and recomputed during backward.
        # Uses less GPU memory, costs roughly one extra forward pass of compute.
        args.use_checkpoint = True

    print(args)

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    model = get_model(args)
    patch_size = model.encoder.patch_embed.patch_size
    print("Patch size = %s" % str(patch_size))
    args.window_size = (args.num_frames // 2, args.input_size // patch_size[0], args.input_size // patch_size[1])
    args.patch_size = patch_size

    # Optionally start from the authors' trained weights (model weights only, no optimizer state).
    # A trained model should give a low, stable loss (~0.42 at the end of the authors' UCF-101 run),
    # which is a quick check that data and model are wired up correctly.
    if args.init_from:
        # weights_only=False: the authors' file may also store Python objects (e.g. args); we trust it.
        ckpt = torch.load(args.init_from, map_location='cpu', weights_only=False)
        state_dict = ckpt.get('model', ckpt.get('module', ckpt))
        model.load_state_dict(state_dict, strict=True)
        print("Loaded initial weights from %s" % args.init_from)

    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()
    sampler_rank = global_rank
    total_batch_size = args.batch_size * num_tasks

    if args.synthetic_data:
        # No video decoding at all: the same random batch is reused every step (see engine_for_benchmark.py).
        dataset_train, sampler_train = None, None
        num_training_steps_per_epoch = args.synthetic_num_clips // total_batch_size
    else:
        # get dataset
        dataset_train = build_pretraining_dataset(args)

        num_training_steps_per_epoch = len(dataset_train) // total_batch_size

        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=sampler_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))


    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
    else:
        log_writer = None

    if args.synthetic_data:
        data_loader_train = SyntheticVideoLoader(
            args.batch_size, args.num_frames, args.input_size, args.window_size, args.mask_ratio, device)
    else:
        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, sampler=sampler_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=True,
            worker_init_fn=utils.seed_worker
        )

    model.to(device)
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params: {} M'.format(n_parameters / 1e6))

    args.lr = args.lr * total_batch_size / 256
    args.min_lr = args.min_lr * total_batch_size / 256
    args.warmup_lr = args.warmup_lr * total_batch_size / 256
    print("LR = %.8f" % args.lr)
    print("Batch size = %d" % total_batch_size)
    print("Number of training steps = %d" % num_training_steps_per_epoch)
    print("Number of training examples per epoch = %d" % (total_batch_size * num_training_steps_per_epoch))

    if args.distributed and args.strategy == 'fsdp':
        # ---- FSDP: every GPU stores only a 1/N slice of the weights, gradients and optimizer state.
        # Each transformer Block is its own FSDP unit: its full weights are gathered just before
        # the block runs and freed right after, so only one block is "whole" at a time.
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        from modeling_finetune import Block

        # Work out which weights get weight decay BEFORE wrapping, with exactly the same rule as
        # optim_factory.get_parameter_groups. (After wrapping, FSDP flattens weights to 1-D,
        # which would fool that rule into turning weight decay off for almost everything.)
        skip = model.no_weight_decay()
        decay_names = {n for n, p in model.named_parameters()
                       if p.requires_grad and not (len(p.shape) == 1 or n.endswith(".bias") or n in skip)}
        names_before = {n for n, p in model.named_parameters() if p.requires_grad}

        model = FSDP(
            model,
            auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={Block}),
            device_id=torch.cuda.current_device(),
            use_orig_params=True,      # keep the original parameter names (needed for the 2 param groups)
            sync_module_states=True,   # copy rank 0's weights to all GPUs (DDP does this automatically)
        )
        model_without_ddp = model

        names_after = {n for n, p in model.named_parameters() if p.requires_grad}
        assert names_after == names_before, "FSDP changed parameter names; weight-decay groups would be wrong"
        param_groups = [
            {"params": [p for n, p in model.named_parameters() if n in decay_names],
             "weight_decay": args.weight_decay, "lr_scale": 1.0},
            {"params": [p for n, p in model.named_parameters() if p.requires_grad and n not in decay_names],
             "weight_decay": 0.0, "lr_scale": 1.0},
        ]
        assert args.opt.lower() == 'adamw', "the FSDP path only rebuilds the AdamW optimizer"
        opt_args = dict(lr=args.lr, weight_decay=0.0)
        if args.opt_eps is not None:
            opt_args['eps'] = args.opt_eps
        if args.opt_betas is not None:
            opt_args['betas'] = args.opt_betas
        optimizer = torch.optim.AdamW(param_groups, **opt_args)

        # Mixed-precision loss scaling must agree across GPUs when each GPU holds different
        # gradient shards, so FSDP uses its own "sharded" version of the gradient scaler.
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
        loss_scaler = NativeScaler()
        loss_scaler._scaler = ShardedGradScaler()
    else:
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
            model_without_ddp = model.module

            if args.strategy == 'powersgd':
                # PowerSGD: before the all-reduce, each gradient matrix is squeezed into two thin
                # low-rank matrices (rank = --powersgd_rank), which are much smaller to send.
                # "Error feedback" (on by default) remembers what was lost and adds it back next step.
                from torch.distributed.algorithms.ddp_comm_hooks import powerSGD_hook as powerSGD
                powersgd_state = powerSGD.PowerSGDState(
                    process_group=None,
                    matrix_approximation_rank=args.powersgd_rank,
                    # The default (1000) means "use normal all-reduce for the first 1000 steps",
                    # which is longer than a whole benchmark run. Start compressing at step 2.
                    start_powerSGD_iter=2,
                )
                model.register_comm_hook(powersgd_state, powerSGD.powerSGD_hook)
                print("PowerSGD enabled, rank = %d" % args.powersgd_rank)

        optimizer = create_optimizer(
            args, model_without_ddp)
        loss_scaler = NativeScaler()

    print("Use step level LR & WD scheduler!")
    lr_schedule_values = utils.cosine_scheduler(
        args.lr, args.min_lr, args.epochs, num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs, warmup_steps=args.warmup_steps,
    )
    if args.weight_decay_end is None:
        args.weight_decay_end = args.weight_decay
    wd_schedule_values = utils.cosine_scheduler(
        args.weight_decay, args.weight_decay_end, args.epochs, num_training_steps_per_epoch)
    print("Max WD = %.7f, Min WD = %.7f" % (max(wd_schedule_values), min(wd_schedule_values)))

    if args.max_steps > 0:
        # ---- benchmark mode: run a fixed number of timed steps, write results/*.json, stop.
        # No checkpoint is loaded or saved here (that is what makes FSDP easy to support).
        data_iter = endless_batches(data_loader_train, sampler_train if args.distributed else None)
        run_benchmark(args, model, data_iter, optimizer, loss_scaler, device,
                      lr_schedule_values, wd_schedule_values, patch_size[0], args.normlize_target)
        return

    utils.auto_load_model(
        args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)
    torch.cuda.empty_cache()
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        if log_writer is not None:
            log_writer.set_step(epoch * num_training_steps_per_epoch)
        train_stats = train_one_epoch(
            model, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, log_writer=log_writer,
            start_steps=epoch * num_training_steps_per_epoch,
            lr_schedule_values=lr_schedule_values,
            wd_schedule_values=wd_schedule_values,
            patch_size=patch_size[0],
            normlize_target=args.normlize_target,
        )
        if args.output_dir:
            if (epoch + 1) % args.save_ckpt_freq == 0 or epoch + 1 == args.epochs:
                utils.save_model(
                    args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                    loss_scaler=loss_scaler, epoch=epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     'epoch': epoch, 'n_parameters': n_parameters}

        if args.output_dir and utils.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    opts = get_args()
    if opts.output_dir:
        Path(opts.output_dir).mkdir(parents=True, exist_ok=True)
    main(opts)
