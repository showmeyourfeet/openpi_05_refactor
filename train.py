"""
PyTorch training entrypoint for Pi05 with multi-GPU and multi-node (DDP) support.

Usage
Single GPU:
  python openpi_05_refactor/train.py <config_name> --exp_name <run_name>
  Example:
  python openpi_05_refactor/train.py pi05_g1d_configuration_task --exp_name first_run
  python openpi_05_refactor/train.py pi05_g1d_configuration_task --exp_name first_run --resume
Multi-GPU (single node):
  torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> openpi_05_refactor/train.py <config_name> --exp_name <run_name>
  Example:
  torchrun --standalone --nnodes=1 --nproc_per_node=4 openpi_05_refactor/train.py pi05_g1d_configuration_task --exp_name first_run
Multi-Node Training:
    torchrun \
    --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> --node_rank=<rank_of_node> \
    --master_addr=<master_ip> --master_port=<port> \
    openpi_05_refactor/train.py <config_name> --exp_name=<run_name>
"""

import gc
import logging
import os
import platform
import shutil
import time

import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
from torch.utils.tensorboard import SummaryWriter

from models.pi05_config import Pi05Config
from models.pi05_model import Pi05Model
from models.observation import Observation
import shared.normalize as _normalize
import training.config as _config
import training.data_loader as _data


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

        if os.environ.get("TORCH_DISTRIBUTED_DEBUG") is None:
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def build_datasets(config: _config.TrainConfig):
    data_loader = _data.create_data_loader(config, shuffle=True)
    return data_loader, data_loader.data_config()


def get_model_state_dict(model):
    """Get state dict from model, handling DDP wrapper."""
    return (
        model.module.state_dict()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.state_dict()
    )


def get_model_parameters(model):
    """Get parameters from model, handling DDP wrapper."""
    return (
        model.module.parameters()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.parameters()
    )


def save_checkpoint(model, optimizer, global_step, config, is_main, data_config):
    """Save checkpoints with minimal disk usage:
    - 'latest/': overwritten every save_interval, trainable params + optimizer for resuming.
    - '<step>/': kept at keep_period intervals, trainable params only for inference selection.
    - On final step: save full merged model for direct inference use.

    When pytorch_trainable_patterns is set, only trainable (requires_grad) parameters are saved
    in latest/ and periodic snapshots. A merge script or the final-step save produces the full model.
    """
    if not is_main:
        return

    if not ((global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps - 1):
        return

    model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    is_final_step = (global_step == config.num_train_steps - 1)
    has_freeze = config.pytorch_trainable_patterns is not None

    def _save_norm_stats(target_dir):
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(target_dir / "assets" / data_config.asset_id, norm_stats)

    def _save_trainable_only(target_dir):
        """Save only trainable parameters as a delta checkpoint."""
        trainable_sd = {
            name: param.data for name, param in model_to_save.named_parameters() if param.requires_grad
        }
        safetensors.torch.save_file(trainable_sd, target_dir / "trainable_params.safetensors")

    def _atomic_save(tmp_dir, final_dir, save_fn):
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        save_fn(tmp_dir)
        if final_dir.exists():
            shutil.rmtree(final_dir)
        tmp_dir.rename(final_dir)

    # --- Always overwrite 'latest/' for resume ---
    def _save_latest(d):
        if has_freeze:
            _save_trainable_only(d)
        else:
            safetensors.torch.save_model(model_to_save, d / "model.safetensors")
        torch.save(optimizer.state_dict(), d / "optimizer.pt")
        torch.save({"global_step": global_step, "timestamp": time.time()}, d / "metadata.pt")
        _save_norm_stats(d)

    _atomic_save(config.checkpoint_dir / "tmp_latest", config.checkpoint_dir / "latest", _save_latest)
    logging.info(f"Saved latest checkpoint at step {global_step}")

    # --- Keep snapshots at keep_period intervals (trainable params only) ---
    if config.keep_period and (global_step % config.keep_period == 0):
        def _save_snap(d):
            if has_freeze:
                _save_trainable_only(d)
            else:
                safetensors.torch.save_model(model_to_save, d / "model.safetensors")
            torch.save({"global_step": global_step, "timestamp": time.time()}, d / "metadata.pt")
            _save_norm_stats(d)

        _atomic_save(config.checkpoint_dir / f"tmp_{global_step}", config.checkpoint_dir / f"{global_step}", _save_snap)
        logging.info(f"Saved snapshot at step {global_step}")

    # --- Final step: save full merged model for direct inference ---
    if is_final_step:
        def _save_final(d):
            safetensors.torch.save_model(model_to_save, d / "model.safetensors")
            torch.save({"global_step": global_step, "timestamp": time.time()}, d / "metadata.pt")
            _save_norm_stats(d)

        _atomic_save(config.checkpoint_dir / "tmp_final", config.checkpoint_dir / "final", _save_final)
        logging.info(f"Saved full merged model at step {global_step} -> final/")


def load_checkpoint(model, optimizer, checkpoint_dir, device):
    """Load checkpoint from 'latest/' directory and return the global step.
    Supports both full model checkpoints and trainable-only delta checkpoints.
    """
    ckpt_dir = checkpoint_dir / "latest"

    if not ckpt_dir.exists():
        # Fallback: try numbered directories for backward compatibility
        checkpoint_steps = [
            int(d.name)
            for d in checkpoint_dir.iterdir()
            if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
        ]
        if not checkpoint_steps:
            raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
        latest_step = max(checkpoint_steps)
        ckpt_dir = checkpoint_dir / f"{latest_step}"
        logging.info(f"No 'latest/' found, falling back to step {latest_step}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    try:
        model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model

        full_path = ckpt_dir / "model.safetensors"
        delta_path = ckpt_dir / "trainable_params.safetensors"

        if full_path.exists():
            logging.info(f"Loading full model from {ckpt_dir}")
            safetensors.torch.load_model(model_to_load, full_path, device=str(device))
        elif delta_path.exists():
            logging.info(f"Loading trainable params delta from {ckpt_dir}")
            delta_sd = safetensors.torch.load_file(delta_path, device=str(device))
            model_sd = model_to_load.state_dict()
            model_sd.update(delta_sd)
            model_to_load.load_state_dict(model_sd)
            del delta_sd, model_sd
        else:
            raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")

        torch.cuda.empty_cache()
        gc.collect()

        optimizer_path = ckpt_dir / "optimizer.pt"
        if optimizer_path.exists():
            logging.info("Loading optimizer state...")
            optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
            optimizer.load_state_dict(optimizer_state_dict)
            del optimizer_state_dict
            torch.cuda.empty_cache()
            gc.collect()
        else:
            logging.warning("No optimizer state found, optimizer will start fresh")

        metadata = torch.load(ckpt_dir / "metadata.pt", map_location=device, weights_only=False)
        global_step = metadata.get("global_step", 0)
        del metadata

        logging.info(f"Successfully resumed from step {global_step}")
        return global_step

    except RuntimeError as e:
        if "out of memory" in str(e):
            torch.cuda.empty_cache()
            gc.collect()
            logging.error(f"Out of memory error while loading checkpoint: {e!s}")
            raise RuntimeError(
                "Out of memory while loading checkpoint. Try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            ) from e
        raise


def get_latest_checkpoint_step(checkpoint_dir):
    """Get the latest checkpoint step number from a checkpoint directory."""
    latest_dir = checkpoint_dir / "latest"
    if latest_dir.exists() and (latest_dir / "metadata.pt").exists():
        metadata = torch.load(latest_dir / "metadata.pt", map_location="cpu", weights_only=False)
        return metadata.get("global_step", 0)
    # Fallback to numbered directories
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]
    return max(checkpoint_steps) if checkpoint_steps else None


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


def _observation_to_device(observation: Observation, device) -> Observation:
    """Move all tensor fields of an Observation to the specified device."""
    def _move(x):
        if isinstance(x, torch.Tensor):
            return x.to(device)
        return x

    return Observation(
        images={k: _move(v) for k, v in observation.images.items()},
        image_masks={k: _move(v) for k, v in observation.image_masks.items()},
        state=_move(observation.state),
        tokenized_prompt=_move(observation.tokenized_prompt) if observation.tokenized_prompt is not None else None,
        tokenized_prompt_mask=_move(observation.tokenized_prompt_mask) if observation.tokenized_prompt_mask is not None else None,
        token_ar_mask=_move(observation.token_ar_mask) if observation.token_ar_mask is not None else None,
        token_loss_mask=_move(observation.token_loss_mask) if observation.token_loss_mask is not None else None,
    )


def train_loop(config: _config.TrainConfig):
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    set_seed(config.seed, local_rank)

    # Initialize checkpoint directory
    resuming = False
    if config.resume:
        exp_checkpoint_dir = config.checkpoint_dir
        if exp_checkpoint_dir.exists():
            latest_step = get_latest_checkpoint_step(exp_checkpoint_dir)
            if latest_step is not None:
                resuming = True
                logging.info(
                    f"Resuming from experiment checkpoint directory: {exp_checkpoint_dir} at step {latest_step}"
                )
            else:
                raise FileNotFoundError(f"No valid checkpoints found in {exp_checkpoint_dir} for resume")
        else:
            raise FileNotFoundError(f"Experiment checkpoint directory {exp_checkpoint_dir} does not exist for resume")
    elif is_main and config.overwrite and config.checkpoint_dir.exists():
        shutil.rmtree(config.checkpoint_dir)
        logging.info(f"Overwriting checkpoint directory: {config.checkpoint_dir}")

    # Create checkpoint directory (only on main process to avoid race conditions)
    if is_main and not resuming:
        exp_checkpoint_dir = config.checkpoint_dir
        exp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Created experiment checkpoint directory: {exp_checkpoint_dir}")

    # Synchronize all processes before proceeding
    if use_ddp:
        dist.barrier()

    # Initialize TensorBoard writer (only on main process)
    tb_writer = None
    if is_main:
        tb_log_dir = config.checkpoint_dir / "tb_logs"
        tb_log_dir.mkdir(parents=True, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=str(tb_log_dir))
        logging.info(f"TensorBoard logs: {tb_log_dir}")

    # Build data loader
    world_size = torch.distributed.get_world_size() if use_ddp else 1
    effective_batch_size = config.batch_size // world_size
    logging.info(
        f"Using batch size per GPU: {effective_batch_size} (total batch size across {world_size} GPUs: {config.batch_size})"
    )

    loader, data_config = build_datasets(config)

    # Build model - config.model is always Pi05Config
    model_cfg = config.model
    # Update dtype to match pytorch_training_precision
    object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)

    model = Pi05Model(model_cfg).to(device)

    if hasattr(model, "gradient_checkpointing_enable"):
        enable_gradient_checkpointing = True
        model.gradient_checkpointing_enable()
        logging.info("Enabled gradient checkpointing for memory optimization")
    else:
        enable_gradient_checkpointing = False
        logging.info("Gradient checkpointing is not supported for this model")

    # Log initial memory usage after model creation
    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    # Enable memory optimizations for large-scale training
    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
        logging.info("Enabled memory optimizations for 8+ GPU training")

    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
            static_graph=world_size >= 8,
        )

    # Load weights from weight_loader if specified (for fine-tuning)
    if config.pytorch_weight_path is not None:
        logging.info(f"Loading weights from: {config.pytorch_weight_path}")
        model_path = os.path.join(config.pytorch_weight_path, "model.safetensors")
        safetensors.torch.load_model(
            (model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model), model_path
        )
        logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")

    # Freeze parameters based on config.pytorch_trainable_patterns
    freeze_patterns = config.pytorch_trainable_patterns
    if freeze_patterns:
        base_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        trainable_count = 0
        frozen_count = 0
        for name, param in base_model.named_parameters():
            if any(p in name for p in freeze_patterns):
                param.requires_grad = True
                trainable_count += param.numel()
            else:
                param.requires_grad = False
                frozen_count += param.numel()
        logging.info(
            f"Parameter freeze: trainable={trainable_count/1e6:.1f}M, frozen={frozen_count/1e6:.1f}M"
        )

    # Optimizer + learning rate schedule from config
    warmup_steps = config.lr_schedule.warmup_steps
    peak_lr = config.lr_schedule.peak_lr
    decay_steps = config.lr_schedule.decay_steps
    end_lr = config.lr_schedule.decay_lr

    # Create optimizer - only include parameters that require gradients
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    logging.info(f"Optimizer will update {len(trainable_params)} parameter tensors")
    optim = torch.optim.AdamW(
        trainable_params,
        lr=peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )

    # Load checkpoint if resuming
    global_step = 0
    if resuming:
        global_step = load_checkpoint(model, optim, config.checkpoint_dir, device)
        logging.info(f"Resumed training from step {global_step}")

    def lr_schedule(step: int):
        if step < warmup_steps:
            init_lr = peak_lr / (warmup_steps + 1)
            return init_lr + (peak_lr - init_lr) * step / warmup_steps
        # cosine decay
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (peak_lr - end_lr) * cos

    model.train()
    start_time = time.time()
    infos = []  # Collect stats over log interval
    if is_main:
        logging.info(
            f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}"
        )
        logging.info(
            f"Training config: batch_size={config.batch_size}, effective_batch_size={effective_batch_size}, num_train_steps={config.num_train_steps}"
        )
        logging.info(f"Memory optimizations: gradient_checkpointing={enable_gradient_checkpointing}")
        logging.info(
            f"LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}"
        )
        logging.info(
            f"Optimizer: AdamW, weight_decay={config.optimizer.weight_decay}, clip_norm={config.optimizer.clip_gradient_norm}"
        )
        logging.info("EMA is not supported for PyTorch training")
        logging.info(f"Training precision: {model_cfg.dtype}")

    # Training loop
    pbar = (
        tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc="Training", disable=not is_main)
        if is_main
        else None
    )

    while global_step < config.num_train_steps:
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step // len(loader))

        for observation, actions in loader:
            if global_step >= config.num_train_steps:
                break

            # Move observation to device
            observation = _observation_to_device(observation, device)  # noqa: PLW2901
            actions = actions.to(torch.float32).to(device)  # noqa: PLW2901

            # Update LR
            for pg in optim.param_groups:
                pg["lr"] = lr_schedule(global_step)

            # Forward pass
            losses = model(observation, actions)
            if isinstance(losses, list | tuple):
                losses = torch.stack(losses)
            elif not isinstance(losses, torch.Tensor):
                losses = torch.tensor(losses, device=device, dtype=torch.float32)

            loss = losses.mean()

            # Backward pass
            loss.backward()

            # Log memory usage after backward pass
            if global_step < 5 and is_main and torch.cuda.is_available():
                log_memory_usage(device, global_step, "after_backward")

            # Gradient clipping
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.optimizer.clip_gradient_norm)

            # Optimizer step
            optim.step()
            optim.zero_grad(set_to_none=True)

            # Clear gradients more aggressively
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.detach_()
                    param.grad = None

            # Collect stats
            if is_main:
                infos.append(
                    {
                        "loss": loss.item(),
                        "learning_rate": optim.param_groups[0]["lr"],
                        "grad_norm": float(grad_norm) if isinstance(grad_norm, torch.Tensor) else grad_norm,
                    }
                )

            if is_main and (global_step % config.log_interval == 0):
                elapsed = time.time() - start_time

                # Average stats over log interval
                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)

                avg_grad_norm = None
                if any("grad_norm" in info for info in infos):
                    vals = [
                        info["grad_norm"] for info in infos if "grad_norm" in info and info["grad_norm"] is not None
                    ]
                    if len(vals) > 0:
                        avg_grad_norm = sum(vals) / len(vals)
                logging.info(
                    f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"
                    if avg_grad_norm is not None
                    else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"
                )

                # Log to TensorBoard
                if tb_writer is not None:
                    tb_writer.add_scalar("train/loss", avg_loss, global_step)
                    tb_writer.add_scalar("train/learning_rate", avg_lr, global_step)
                    tb_writer.add_scalar("train/time_per_step", elapsed / config.log_interval, global_step)
                    if avg_grad_norm is not None:
                        tb_writer.add_scalar("train/grad_norm", avg_grad_norm, global_step)

                start_time = time.time()
                infos = []

            global_step += 1
            save_checkpoint(model, optim, global_step, config, is_main, data_config)

            # Update progress bar
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {"loss": f"{loss.item():.4f}", "lr": f"{optim.param_groups[0]['lr']:.2e}", "step": global_step}
                )

    # Close progress bar
    if pbar is not None:
        pbar.close()

    # Close TensorBoard writer
    if tb_writer is not None:
        tb_writer.close()

    cleanup_ddp()


def main():
    init_logging()
    config = _config.cli()
    train_loop(config)


if __name__ == "__main__":
    main()
