import os

import torch


def is_deepspeed_enabled(args):
    return bool(args.get("use_deepspeed", False) or args.get("deepspeed", False))


def get_local_rank(args):
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    return int(args.get("local_rank", -1))


def init_distributed_if_needed(args):
    if not is_deepspeed_enabled(args):
        return

    import deepspeed

    if torch.cuda.is_available():
        local_rank = get_local_rank(args)
        if local_rank >= 0:
            torch.cuda.set_device(local_rank)

    if not torch.distributed.is_available():
        return

    if not torch.distributed.is_initialized():
        deepspeed.init_distributed()


def get_world_size():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    return 1


def get_rank():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def is_main_process():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def build_deepspeed_config(args):
    if args.get("deepspeed_config", None):
        return args["deepspeed_config"]

    grad_accum = int(args.get("gradient_accumulation_steps", 1))
    micro_batch = int(args["batch_size"])
    zero_stage = int(args.get("deepspeed_zero_stage", 0))
    fp16_enabled = bool(args.get("deepspeed_fp16", False))
    bf16_enabled = bool(args.get("deepspeed_bf16", False))

    return {
        "train_micro_batch_size_per_gpu": micro_batch,
        "train_batch_size": micro_batch * grad_accum * get_world_size(),
        "gradient_accumulation_steps": grad_accum,
        "zero_optimization": {
            "stage": zero_stage
        },
        "fp16": {
            "enabled": fp16_enabled
        },
        "bf16": {
            "enabled": bf16_enabled
        },
        "steps_per_print": int(args.get("deepspeed_steps_per_print", 1000)),
    }


def initialize_engine(args, model, optimizer=None, lr_scheduler=None):
    if not is_deepspeed_enabled(args):
        return None, optimizer, lr_scheduler

    try:
        import deepspeed
    except ImportError as exc:
        raise ImportError(
            "DeepSpeed is enabled, but package 'deepspeed' is not installed. "
            "Install it in the training environment first."
        ) from exc

    init_distributed_if_needed(args)
    config = build_deepspeed_config(args)
    engine, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        config=config,
    )
    return engine, optimizer, lr_scheduler
