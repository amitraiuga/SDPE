#!/usr/bin/env python3
"""
prepare_control_positions.py
Production-Grade Block-Local Position Artifact Generator for the 13 + 2 + 5 Suite.
Loads locked context-specific packed token tensors and dictionaries,
computes immutable input hashes pre-generation,
generates block-local normalized position tensors via explicit little-endian memory-mapped raw binary streams,
validates strict monotonicity, bounds, and byte-count integrity pre-promotion,
and outputs atomic raw binary artifacts and JSON manifests.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

LOCKED_ANCHOR_TOKEN_ID = 50256
DICTIONARY_DIR = "configs/dictionaries"
POSITION_DTYPE = np.dtype("<i8")


def require_locked_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required locked file not found: {path}")
    return path


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_locked_token_id_set(filename: str, padded_vocab_size: int) -> torch.Tensor:
    path = require_locked_file(os.path.join(DICTIONARY_DIR, filename))
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if tensor.ndim != 1:
        raise ValueError(f"Dictionary {filename} must be a flat 1D tensor.")
    if tensor.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"Dictionary {filename} must use an integer dtype.")
    if tensor.numel() == 0:
        raise ValueError(f"Dictionary {filename} cannot be empty.")
    if torch.any(tensor < 0):
        raise ValueError(f"Dictionary {filename} contains negative token IDs")
    if torch.any(tensor >= padded_vocab_size):
        raise ValueError(f"Dictionary {filename} contains an out-of-range token ID")
    return torch.unique(tensor.to(torch.long), sorted=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Production Block-Local Position Generator")
    parser.add_argument("--tokens_path", type=str, required=True, help="Path to context-specific packed token tensor (.pt)")
    parser.add_argument("--out_path", type=str, required=True, help="Path for output raw binary position artifact (.bin)")
    parser.add_argument("--manifest_out", type=str, required=True, help="Path for output position JSON manifest")
    parser.add_argument("--position_mode", type=str, required=True, choices=[
        "sdpe_full", "uniform", "freq_random", "occ_random",
        "layout_only", "punctuation_only", "brackets_only",
        "code_markup_only", "full_without_punctuation"
    ])
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--padded_vocab_size", type=int, default=50304, help="Padded vocabulary size for token ID validation")
    parser.add_argument("--uniform_numerator", type=int, default=4411, help="Numerator for integer uniform position scaling")
    parser.add_argument("--uniform_denominator", type=int, default=5000, help="Denominator for integer uniform position scaling")
    parser.add_argument("--batch_blocks", type=int, default=10000, help="Number of blocks processed simultaneously to maintain low RAM")
    return parser.parse_args()


def validate_anchor_semantics_unit_test():
    """Validates the locked anchor semantic rule: [50256, 100, 200, 300] -> [0, 0, 1, 2] with no frozen payload."""
    test_block = torch.tensor([[LOCKED_ANCHOR_TOKEN_ID, 100, 200, 300]], dtype=torch.int64)
    is_frozen = torch.zeros((1, 4), dtype=torch.bool)
    is_frozen[:, 0] = True
    is_content = ~is_frozen
    batch_pos = (torch.cumsum(is_content.to(torch.int64), dim=1) - 1).clamp_min(0)
    expected = torch.tensor([[0, 0, 1, 2]], dtype=torch.int64)
    if not torch.equal(batch_pos, expected):
        raise RuntimeError(f"Anchor semantics unit test failed: got {batch_pos}, expected {expected}")


def main():
    args = parse_args()

    # Pre-allocation argument validations
    if args.block_size <= 1:
        raise ValueError("block_size must be greater than 1")
    if args.batch_blocks <= 0:
        raise ValueError("batch_blocks must be positive")
    if args.padded_vocab_size <= LOCKED_ANCHOR_TOKEN_ID:
        raise ValueError("padded_vocab_size must include the anchor token")
    if args.uniform_numerator <= 0:
        raise ValueError("uniform_numerator must be positive")
    if args.uniform_denominator <= 0:
        raise ValueError("uniform_denominator must be positive")
    if args.uniform_numerator > args.uniform_denominator:
        raise ValueError("Uniform compression ratio must not exceed 1")

    tokens_path = require_locked_file(args.tokens_path)
    out_path = Path(args.out_path)
    manifest_out = Path(args.manifest_out)

    if out_path.suffix != ".bin":
        raise ValueError("out_path must use the .bin extension")
    if out_path.exists():
        raise FileExistsError(f"Position artifact already exists: {out_path}")
    if manifest_out.exists():
        raise FileExistsError(f"Position manifest already exists: {manifest_out}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    # Run anchor semantic unit test
    validate_anchor_semantics_unit_test()

    print(f"[INFO] Generating raw binary block-local positions for mode '{args.position_mode}' using tokens from {tokens_path}", flush=True)

    # Load packed tokens with memory mapping
    tokens = torch.load(tokens_path, map_location="cpu", mmap=True)
    if tokens.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"Token tensor must use an integer dtype, got {tokens.dtype}")
    if tokens.ndim != 1:
        raise ValueError("Packed token tensor must be 1-dimensional.")
    
    total_elements = tokens.numel()
    if total_elements == 0:
        raise ValueError("Packed token tensor is empty")
    if total_elements % args.block_size != 0:
        raise ValueError(f"Total token elements ({total_elements}) is not divisible by block_size ({args.block_size}).")

    num_blocks = total_elements // args.block_size
    tokens_matrix = tokens.view(num_blocks, args.block_size)

    dictionary_path = None
    freeze_set = None

    if args.position_mode == "sdpe_full":
        dictionary_path = require_locked_file(os.path.join(DICTIONARY_DIR, "structural_token_ids.pt"))
        freeze_set = load_locked_token_id_set("structural_token_ids.pt", args.padded_vocab_size)
    elif args.position_mode == "uniform":
        pass
    elif args.position_mode == "freq_random":
        dictionary_path = require_locked_file(os.path.join(DICTIONARY_DIR, "s_freq_random.pt"))
        freeze_set = load_locked_token_id_set("s_freq_random.pt", args.padded_vocab_size)
    elif args.position_mode == "occ_random":
        dictionary_path = require_locked_file(os.path.join(DICTIONARY_DIR, "s_occ_random.pt"))
        freeze_set = load_locked_token_id_set("s_occ_random.pt", args.padded_vocab_size)
    elif args.position_mode == "layout_only":
        dictionary_path = require_locked_file(os.path.join(DICTIONARY_DIR, "s_layout_only.pt"))
        freeze_set = load_locked_token_id_set("s_layout_only.pt", args.padded_vocab_size)
    elif args.position_mode == "punctuation_only":
        dictionary_path = require_locked_file(os.path.join(DICTIONARY_DIR, "s_punctuation_only.pt"))
        freeze_set = load_locked_token_id_set("s_punctuation_only.pt", args.padded_vocab_size)
    elif args.position_mode == "brackets_only":
        dictionary_path = require_locked_file(os.path.join(DICTIONARY_DIR, "s_brackets_only.pt"))
        freeze_set = load_locked_token_id_set("s_brackets_only.pt", args.padded_vocab_size)
    elif args.position_mode == "code_markup_only":
        dictionary_path = require_locked_file(os.path.join(DICTIONARY_DIR, "s_code_markup_only.pt"))
        freeze_set = load_locked_token_id_set("s_code_markup_only.pt", args.padded_vocab_size)
    elif args.position_mode == "full_without_punctuation":
        dictionary_path = require_locked_file(os.path.join(DICTIONARY_DIR, "s_full_without_punctuation.pt"))
        freeze_set = load_locked_token_id_set("s_full_without_punctuation.pt", args.padded_vocab_size)
    else:
        raise ValueError(f"Unknown position mode: {args.position_mode}")

    # Compute immutable input hashes prior to binary generation and promotion
    tokens_sha256 = sha256_file(tokens_path)
    dictionary_sha256 = None
    dictionary_token_count = None

    if dictionary_path is not None:
        dictionary_sha256 = sha256_file(dictionary_path)
        dictionary_token_count = int(freeze_set.numel())

    tmp_out_path = out_path.with_suffix(".bin.tmp")
    pos_mmap = None

    try:
        # Initialize explicit little-endian raw binary output file via numpy memmap
        pos_mmap = np.memmap(tmp_out_path, dtype=POSITION_DTYPE, mode='w+', shape=(total_elements,))

        print("[INFO] Computing vectorized block-local positions...", flush=True)

        realized_same_pos_count = 0
        total_transitions = num_blocks * (args.block_size - 1)
        min_pos = total_elements
        max_pos = -1

        batch_blocks = args.batch_blocks
        for start_b in range(0, num_blocks, batch_blocks):
            end_b = min(start_b + batch_blocks, num_blocks)
            block_batch = tokens_matrix[start_b:end_b]

            # Validate token batch ranges
            if torch.any(block_batch < 0):
                raise ValueError(f"Token batch beginning at block {start_b} contains negative token IDs")
            if torch.any(block_batch >= args.padded_vocab_size):
                raise ValueError(f"Token batch beginning at block {start_b} contains out-of-range token IDs")

            # Validate anchor token at index 0 across the batch
            if not torch.all(block_batch[:, 0] == LOCKED_ANCHOR_TOKEN_ID):
                raise ValueError("One or more blocks fail anchor validation: expected anchor token at index 0")

            if args.position_mode == "uniform":
                local_idx = torch.arange(args.block_size, dtype=torch.int64)
                uniform_row = (local_idx * args.uniform_numerator) // args.uniform_denominator
                uniform_row[0] = 0
                batch_pos = uniform_row.unsqueeze(0).expand(end_b - start_b, -1)
            else:
                is_frozen = torch.isin(block_batch, freeze_set)
                is_frozen[:, 0] = True  # Anchor is non-content per locked mathematical contract
                is_content = ~is_frozen

                batch_pos = (torch.cumsum(is_content.to(torch.int64), dim=1) - 1).clamp_min(0)
                batch_pos -= batch_pos[:, :1]

            # Invariants validation per batch
            if torch.any(batch_pos[:, 0] != 0):
                raise ValueError("Position anchor must equal zero.")
            if not torch.all(batch_pos[:, 1:] >= batch_pos[:, :-1]):
                raise ValueError("Positions must be non-decreasing.")
            if batch_pos.max().item() >= args.block_size:
                raise ValueError(f"position {batch_pos.max().item()} exceeds RoPE cache range [0, {args.block_size})")

            realized_same_pos_count += (batch_pos[:, 1:] == batch_pos[:, :-1]).sum().item()
            current_min = int(batch_pos.min().item())
            current_max = int(batch_pos.max().item())
            if current_min < min_pos:
                min_pos = current_min
            if current_max > max_pos:
                max_pos = current_max

            flat_batch = batch_pos.reshape(-1).numpy()
            pos_mmap[start_b * args.block_size : end_b * args.block_size] = flat_batch

        pos_mmap.flush()
        del pos_mmap
        pos_mmap = None

        # Pre-promotion byte-count and SHA256 validation on temporary artifact
        expected_bytes = total_elements * POSITION_DTYPE.itemsize
        actual_bytes = os.path.getsize(tmp_out_path)
        if actual_bytes != expected_bytes:
            raise ValueError(f"Temporary position artifact byte-count mismatch: actual={actual_bytes}, expected={expected_bytes}")

        pos_sha256 = sha256_file(tmp_out_path)
        os.replace(tmp_out_path, out_path)

    except Exception:
        if pos_mmap is not None:
            try:
                del pos_mmap
            except Exception:
                pass
        if tmp_out_path.exists():
            tmp_out_path.unlink()
        raise

    manifest = {
        "position_mode": args.position_mode,
        "tokens_path": str(tokens_path),
        "tokens_sha256": tokens_sha256,
        "block_size": args.block_size,
        "element_count": total_elements,
        "block_count": num_blocks,
        "artifact_format": "raw_binary",
        "dtype": "int64",
        "byte_order": "little",
        "byte_count": actual_bytes,
        "anchor_token_id": LOCKED_ANCHOR_TOKEN_ID,
        "padded_vocab_size": args.padded_vocab_size,
        "batch_blocks": args.batch_blocks,
        "realized_freeze_rate_pct": float(100.0 * realized_same_pos_count / max(1, total_transitions)),
        "min_position": min_pos,
        "max_position": max_pos,
        "position_artifact_sha256": pos_sha256,
    }

    if dictionary_path is not None:
        manifest["dictionary_path"] = str(dictionary_path)
        manifest["dictionary_sha256"] = dictionary_sha256
        manifest["dictionary_token_count"] = dictionary_token_count
    else:
        manifest["uniform_numerator"] = args.uniform_numerator
        manifest["uniform_denominator"] = args.uniform_denominator

    manifest_tmp = manifest_out.with_suffix(".json.tmp")
    try:
        with open(manifest_tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=4, allow_nan=False)
        os.replace(manifest_tmp, manifest_out)
    except Exception:
        if out_path.exists():
            out_path.unlink()
        raise
    finally:
        if manifest_tmp.exists():
            manifest_tmp.unlink()

    print(f"[✓] Raw binary position artifact successfully generated and verified: {out_path}", flush=True)
    print(f"[✓] SHA256 Manifest written: {manifest_out}", flush=True)


if __name__ == "__main__":
    main()