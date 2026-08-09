#!/usr/bin/env python3
"""
Production-grade resumable DDP trainer for Standard RoPE and
explicit-position variants in the locked 13 + 2 + 5 suite.
"""

import argparse
import contextlib
import hashlib
import math
import os
import random
import signal
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from litgpt.config import Config

# Initialize Distributed Environment
local_rank = int(os.environ.get("LOCAL_RANK", 0))
global_rank = int(os.environ.get("RANK", 0))
world_size = int(os.environ.get("WORLD_SIZE", 1))

if world_size > 1:
    dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)

device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
should_exit = False


def sig_handler(signum, frame):
    global should_exit
    if global_rank == 0:
        print("\n[!] System signal received. Synchronizing exit across ranks...", flush=True)
    should_exit = True


signal.signal(signal.SIGINT, sig_handler)
signal.signal(signal.SIGTERM, sig_handler)


def parse_args():
    parser = argparse.ArgumentParser(description="Production-Grade Hardened Resumable DDP Trainer")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--dataset_sha256", type=str, default="")
    parser.add_argument("--sdpe_pos_path", type=str, default="")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="pythia-160m")
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--max_steps", type=int, default=4577637)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=4200)
    parser.add_argument("--data_order_seed", type=int, default=4201)
    parser.add_argument("--anchor_token_id", type=int, default=50256)
    parser.add_argument("--run_id", type=str, default="run_default")
    parser.add_argument("--source_commit", type=str, default="")
    parser.add_argument("--expected_processed_positions_per_step", type=int, default=65536)
    parser.add_argument(
        "--position_mode",
        type=str,
        default="rope",
        choices=[
            "rope", "sdpe_full", "uniform", "freq_random", "occ_random",
            "layout_only", "punctuation_only", "brackets_only",
            "code_markup_only", "full_without_punctuation",
        ],
    )
    parser.add_argument("--position_artifact_sha256", type=str, default="")
    parser.add_argument("--precision", type=str, default="bf16", choices=["fp32", "bf16"])
    parser.add_argument("--rolling_freq", type=int, default=5000)
    parser.add_argument("--milestone_freq", type=int, default=100000)
    parser.add_argument("--max_hours", type=float, default=167.0)
    return parser.parse_args()


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_lr(step, total_steps, max_lr, min_lr, warmup_steps):
    if step < warmup_steps:
        return max_lr * (step / max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def save_checkpoint(path, model, optimizer, step, base_step_offset, args):
    if world_size > 1:
        dist.barrier()

    local_rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None,
    }

    gathered_rng_states = [None for _ in range(world_size)] if world_size > 1 else [local_rng_state]
    if world_size > 1:
        dist.all_gather_object(gathered_rng_states, local_rng_state)

    resume_contract = {
        "run_id": args.run_id,
        "model_name": args.model_name,
        "block_size": args.block_size,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "data_order_seed": args.data_order_seed,
        "anchor_token_id": args.anchor_token_id,
        "position_mode": args.position_mode,
        "position_artifact_sha256": args.position_artifact_sha256,
        "dataset_sha256": args.dataset_sha256,
        "expected_processed_positions_per_step": args.expected_processed_positions_per_step,
        "runtime_seed_formula": "seed + 1000 * (global_rank + 1)",
        "lr": args.lr,
        "min_lr": args.min_lr,
        "warmup_steps": args.warmup_steps,
        "optimizer_name": "AdamW",
        "optimizer_betas": [0.9, 0.95],
        "weight_decay": 0.1,
        "lr_schedule": "linear_warmup_cosine_v1",
        "permutation_algorithm": "torch_randperm_v1",
        "precision": args.precision,
        "world_size": world_size,
        "source_commit": args.source_commit,
    }

    if global_rank == 0:
        tmp_path = f"{path}.tmp"
        target_model = model.module if world_size > 1 else model
        state = {
            "model": target_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "base_step_offset": base_step_offset,
            "resume_contract": resume_contract,
            "rng_states_by_rank": gathered_rng_states,
        }
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
        print(f"[✓] Atomic checkpoint saved: step {step:,} -> {path}", flush=True)

    if world_size > 1:
        dist.barrier()


def run_training_loop(model, optimizer, tokens, sdpe_pos, block_order, num_blocks, args, cfg, state_vars, file_paths):
    global should_exit
    step, base_step_offset = state_vars
    latest_ckpt, backup_ckpt, metrics_csv = file_paths

    effective_batch = args.batch_size * args.grad_accum * world_size
    processed_positions_per_step = effective_batch * args.block_size
    loss_bearing_targets_per_step = effective_batch * (args.block_size - 1)
    
    step_offset = (base_step_offset + global_rank * args.batch_size) % num_blocks
    is_sdpe = args.position_mode != "rope"

    job_start_time = time.time()
    max_seconds = args.max_hours * 3600.0
    steps_in_this_job = 0

    metrics_list = []
    if os.path.exists(metrics_csv) and global_rank == 0:
        try:
            metrics_df = pd.read_csv(metrics_csv)
            if "step" not in metrics_df.columns:
                raise ValueError(f"Metrics file has no step column: {metrics_csv}")
            metrics_df = metrics_df[metrics_df["step"] <= step].copy()
            metrics_df = metrics_df.drop_duplicates(subset=["step"], keep="last")
            metrics_df = metrics_df.sort_values("step")
            metrics_list = metrics_df.to_dict("records")

            metrics_tmp = f"{metrics_csv}.tmp"
            metrics_df.to_csv(metrics_tmp, index=False)
            os.replace(metrics_tmp, metrics_csv)
        except Exception as exc:
            raise RuntimeError(f"Unable to reconcile metrics file {metrics_csv}: {exc}") from exc

    model.train()
    
    while step < args.max_steps:
        local_stop = should_exit or ((time.time() - job_start_time) >= max_seconds)
        exit_flag = torch.tensor(int(local_stop), dtype=torch.int32, device=device)
        
        if world_size > 1:
            dist.all_reduce(exit_flag, op=dist.ReduceOp.MAX)
            
        if exit_flag.item() != 0:
            should_exit = True
            break

        current_lr = get_lr(step + 1, args.max_steps, args.lr, args.min_lr, args.warmup_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        optimizer.zero_grad()
        accum_loss = 0.0
        accum_same_pos = 0.0
        accum_total_trans = 0.0

        for micro in range(args.grad_accum):
            is_last = micro == (args.grad_accum - 1)
            context = model.no_sync() if (world_size > 1 and not is_last) else contextlib.nullcontext()

            with context:
                base_idx = (step_offset + micro * world_size * args.batch_size) % num_blocks
                logical_indices = (torch.arange(args.batch_size, dtype=torch.long) + base_idx) % num_blocks
                batch_indices = block_order[logical_indices]

                x_batch = tokens[batch_indices].to(device, non_blocking=True)
                
                if steps_in_this_job == 0:
                    anchor_ok = torch.all(x_batch[:, 0] == args.anchor_token_id).item()
                    if not anchor_ok:
                        raise ValueError(f"Rank {global_rank}: initial sequence anchor validation failed.")

                amp_context = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if args.precision == "bf16" and device.type == "cuda"
                    else contextlib.nullcontext()
                )

                if is_sdpe:
                    p_batch = sdpe_pos[batch_indices].to(device, non_blocking=True)
                    p_batch = p_batch - p_batch[:, :1]

                    if not torch.all(p_batch[:, 0] == 0):
                        raise ValueError("Anchor coordinate zero violation.")
                    if not torch.all(p_batch[:, 1:] >= p_batch[:, :-1]):
                        raise ValueError("Non-monotonic position coordinates detected.")

                    with amp_context:
                        logits = model(x_batch, position_ids=p_batch)

                    accum_same_pos += (p_batch[:, 1:] == p_batch[:, :-1]).sum().item()
                    accum_total_trans += p_batch.size(0) * (p_batch.size(1) - 1)
                else:
                    with amp_context:
                        logits = model(x_batch)

                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = x_batch[..., 1:].contiguous()

                loss = F.cross_entropy(
                    shift_logits.float().view(-1, logits.size(-1)),
                    shift_labels.view(-1),
                )
                
                if not torch.isfinite(loss.detach()):
                    raise FloatingPointError(f"Non-finite loss at step {step}, rank {global_rank}")

                loss = loss / args.grad_accum
                loss.backward()
                accum_loss += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {step}")

        optimizer.step()

        step += 1
        steps_in_this_job += 1
        base_step_offset = (base_step_offset + effective_batch) % num_blocks
        step_offset = (base_step_offset + global_rank * args.batch_size) % num_blocks

        should_log = (step % 100 == 0) or (step == args.max_steps)
        if should_log:
            metrics_tensor = torch.tensor(
                [accum_loss, accum_same_pos, accum_total_trans],
                dtype=torch.float64,
                device=device,
            )
            if world_size > 1:
                dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)

            global_loss = metrics_tensor[0].item() / world_size
            step_same_position_rate_pct = (100.0 * metrics_tensor[1].item() / max(1.0, metrics_tensor[2].item())) if is_sdpe else 0.0
        else:
            global_loss = accum_loss
            step_same_position_rate_pct = 0.0

        if step % args.rolling_freq == 0:
            if global_rank == 0 and os.path.exists(latest_ckpt):
                os.replace(latest_ckpt, backup_ckpt)
            save_checkpoint(latest_ckpt, model, optimizer, step, base_step_offset, args)

        if step % args.milestone_freq == 0:
            milestone_path = os.path.join(args.out_dir, f"checkpoint_step_{step}.pth")
            save_checkpoint(milestone_path, model, optimizer, step, base_step_offset, args)

        if global_rank == 0 and should_log:
            elapsed = time.time() - job_start_time
            global_tok_per_sec = (steps_in_this_job * processed_positions_per_step) / elapsed
            total_positions = step * processed_positions_per_step
            total_targets = step * loss_bearing_targets_per_step
            timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if torch.cuda.is_available() else 0.0

            print(
                f"[{timestamp_str}] [{args.position_mode.upper()}] Step {step:,}/{args.max_steps:,} | "
                f"Processed Positions: {total_positions / 1e9:.2f}B | Loss: {global_loss:.4f} | "
                f"Same-Pos Rate: {step_same_position_rate_pct:.1f}% | Speed: {global_tok_per_sec:,.0f} pos/s | "
                f"LR: {current_lr:.2e} | GradNorm: {grad_norm.item():.3f} | VRAM: {vram_gb:.1f}GB",
                flush=True,
            )

            metrics_list.append({
                "step": step,
                "train_loss": global_loss,
                "step_same_position_rate_pct": step_same_position_rate_pct,
                "global_processed_positions_per_sec": global_tok_per_sec,
                "timestamp": timestamp_str,
                "lr": current_lr,
                "grad_norm": grad_norm.item(),
                "vram_gb": round(vram_gb, 2),
                "processed_positions": total_positions,
                "loss_bearing_targets": total_targets,
            })
            metrics_tmp = f"{metrics_csv}.tmp"
            pd.DataFrame(metrics_list).to_csv(metrics_tmp, index=False)
            os.replace(metrics_tmp, metrics_csv)

    if global_rank == 0 and os.path.exists(latest_ckpt):
        os.replace(latest_ckpt, backup_ckpt)
    save_checkpoint(latest_ckpt, model, optimizer, step, base_step_offset, args)


def train():
    args = parse_args()

    if args.position_mode == "rope":
        if args.sdpe_pos_path:
            raise ValueError("RoPE mode must not receive --sdpe_pos_path")
        if args.position_artifact_sha256:
            raise ValueError("RoPE mode must not receive a position-artifact checksum")

    actual_positions_per_step = args.batch_size * args.grad_accum * world_size * args.block_size
    if actual_positions_per_step != args.expected_processed_positions_per_step:
        raise ValueError(
            f"Processed-position batch mismatch: expected {args.expected_processed_positions_per_step}, "
            f"got {actual_positions_per_step} (batch_size={args.batch_size}, grad_accum={args.grad_accum}, "
            f"world_size={world_size}, block_size={args.block_size})"
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if global_rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    if args.dataset_sha256:
        if global_rank == 0:
            actual_dataset_sha = sha256_file(args.data_path)
        else:
            actual_dataset_sha = None

        if world_size > 1:
            values = [actual_dataset_sha]
            dist.broadcast_object_list(values, src=0)
            actual_dataset_sha = values[0]

        if actual_dataset_sha.lower() != args.dataset_sha256.lower():
            raise ValueError(f"Dataset checksum mismatch: expected {args.dataset_sha256}, got {actual_dataset_sha}")

    tokens = torch.load(args.data_path, map_location="cpu", mmap=True)
    if tokens.ndim != 1:
        raise ValueError("Expected a flat 1D token tensor before block packing")
    if tokens.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"Token tensor must use an integer dtype, got {tokens.dtype}")

    seq_len = args.block_size
    num_blocks = len(tokens) // seq_len
    if num_blocks <= 0:
        raise ValueError("Dataset does not contain one complete training block")
    if num_blocks < args.batch_size * world_size:
        raise ValueError("Dataset contains too few blocks for one distributed microbatch")

    tokens = tokens[: num_blocks * seq_len].view(num_blocks, seq_len)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.data_order_seed)
    block_order = torch.randperm(num_blocks, generator=gen)

    is_sdpe = args.position_mode != "rope"
    sdpe_mmap = None
    if is_sdpe:
        if not args.sdpe_pos_path or not os.path.isfile(args.sdpe_pos_path):
            raise FileNotFoundError(f"Position mode '{args.position_mode}' requires a valid --sdpe_pos_path.")
        
        if args.position_artifact_sha256:
            if global_rank == 0:
                actual_pos_sha = sha256_file(args.sdpe_pos_path)
            else:
                actual_pos_sha = None

            if world_size > 1:
                pos_values = [actual_pos_sha]
                dist.broadcast_object_list(pos_values, src=0)
                actual_pos_sha = pos_values[0]

            if actual_pos_sha.lower() != args.position_artifact_sha256.lower():
                raise ValueError(f"Position artifact checksum mismatch: expected {args.position_artifact_sha256}, got {actual_pos_sha}")

        # Load raw binary position artifact via little-endian numpy memmap and wrap as torch tensor
        sdpe_mmap = np.memmap(
            args.sdpe_pos_path,
            dtype=np.dtype("<i8"),
            mode="r",
        )
        sdpe_pos = torch.from_numpy(sdpe_mmap)

        if sdpe_pos.ndim != 1:
            raise ValueError("Expected a flat 1D precomputed position tensor.")
        if sdpe_pos.dtype not in (torch.int32, torch.int64):
            raise TypeError(f"Position tensor must use an integer dtype, got {sdpe_pos.dtype}")
        
        required_position_count = num_blocks * seq_len
        if sdpe_pos.numel() < required_position_count:
            raise ValueError(
                f"Position tensor is shorter than packed token tensor: "
                f"required={required_position_count}, available={sdpe_pos.numel()}"
            )
        sdpe_pos = sdpe_pos[: required_position_count].view(num_blocks, seq_len)
    else:
        sdpe_pos = None

    cfg = Config.from_name(args.model_name, block_size=args.block_size)

    if is_sdpe:
        from SDPE_model import GPT as SDPEGPT
        model = SDPEGPT(cfg).to(device)
    else:
        from Base_model import GPT as BaseGPT
        model = BaseGPT(cfg).to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))

    runtime_seed = args.seed + 1000 * (global_rank + 1)
    random.seed(runtime_seed)
    np.random.seed(runtime_seed)
    torch.manual_seed(runtime_seed)
    torch.cuda.manual_seed(runtime_seed)

    latest_ckpt = os.path.join(args.out_dir, "latest_checkpoint.pth")
    backup_ckpt = os.path.join(args.out_dir, "latest_checkpoint.pth.bak")
    metrics_csv = os.path.join(args.out_dir, "metrics.csv")

    step = 0
    base_step_offset = 0
    loaded_path = latest_ckpt if os.path.exists(latest_ckpt) else (backup_ckpt if os.path.exists(backup_ckpt) else None)

    if loaded_path:
        if global_rank == 0:
            print(f"[+] Resuming state from checkpoint: {loaded_path}", flush=True)
        
        checkpoint = torch.load(loaded_path, map_location=device, weights_only=False)

        ckpt_step = checkpoint.get("step", -1)
        if not (0 <= ckpt_step <= args.max_steps):
            raise ValueError(f"Invalid checkpoint step: {ckpt_step}")

        base_step_offset = checkpoint.get("base_step_offset", 0)
        if not 0 <= base_step_offset < num_blocks:
            raise ValueError(f"Invalid checkpoint data offset: {base_step_offset}; num_blocks={num_blocks}")

        rng_states = checkpoint.get("rng_states_by_rank")
        if rng_states is None or len(rng_states) != world_size:
            raise ValueError("Checkpoint RNG-state count does not match current world size.")

        saved_contract = checkpoint.get("resume_contract")
        if saved_contract is None:
            raise ValueError("Checkpoint does not contain a resume contract dictionary.")

        expected_contract = {
            "run_id": args.run_id,
            "model_name": args.model_name,
            "block_size": args.block_size,
            "max_steps": args.max_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "seed": args.seed,
            "data_order_seed": args.data_order_seed,
            "anchor_token_id": args.anchor_token_id,
            "position_mode": args.position_mode,
            "position_artifact_sha256": args.position_artifact_sha256,
            "dataset_sha256": args.dataset_sha256,
            "expected_processed_positions_per_step": args.expected_processed_positions_per_step,
            "runtime_seed_formula": "seed + 1000 * (global_rank + 1)",
            "lr": args.lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "optimizer_name": "AdamW",
            "optimizer_betas": [0.9, 0.95],
            "weight_decay": 0.1,
            "lr_schedule": "linear_warmup_cosine_v1",
            "permutation_algorithm": "torch_randperm_v1",
            "precision": args.precision,
            "world_size": world_size,
            "source_commit": args.source_commit,
        }

        for key, expected in expected_contract.items():
            actual = saved_contract.get(key)
            if actual != expected:
                raise ValueError(f"Checkpoint contract mismatch for {key}: checkpoint={actual!r}, requested={expected!r}")

        target_model = model.module if world_size > 1 else model
        target_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        step = ckpt_step

        rank_rng = rng_states[global_rank]
        random.setstate(rank_rng["python"])
        np.random.set_state(rank_rng["numpy"])
        torch.set_rng_state(rank_rng["torch_cpu"].cpu())
        if rank_rng["torch_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(rank_rng["torch_cuda"].cpu(), device=device)

    state_vars = (step, base_step_offset)
    file_paths = (latest_ckpt, backup_ckpt, metrics_csv)

    run_training_loop(model, optimizer, tokens, sdpe_pos, block_order, num_blocks, args, cfg, state_vars, file_paths)


def main():
    try:
        train()
    except Exception as exc:
        print(f"[Rank {global_rank}] Fatal training error: {exc}", file=sys.stderr, flush=True)
        if world_size > 1 and dist.is_initialized():
            try:
                dist.abort()
            except Exception:
                pass
        raise
    finally:
        if world_size > 1 and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()