#!/usr/bin/env python3
"""
prepare_dataset.py
Production-Grade Streaming Dataset Preprocessor for the 13 + 2 + 5 Suite.
Tokenizes FineWeb-Edu with locked dataset and tokenizer revisions, packs blocks with explicit anchor token 50256 at index 0 of every block,
writes mmap-compatible tensor artifacts, validates block anchors and chunk-wise content equality pre-promotion,
releases mapped objects deterministically, and generates complete provenance manifests.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

LOCKED_ANCHOR_TOKEN_ID = 50256


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description="Production Dataset Preprocessor")
    parser.add_argument("--out_path", type=str, required=True, help="Path for output context-specific token tensor (.pt)")
    parser.add_argument("--manifest_out", type=str, required=True, help="Path for output dataset JSON manifest")
    parser.add_argument("--block_size", type=int, default=512)
    parser.add_argument("--max_tokens", type=int, default=10_000_000_000)
    parser.add_argument("--tokenizer_name", type=str, default="gpt2")
    parser.add_argument("--tokenizer_revision", type=str, required=True, help="Locked tokenizer revision hash or tag")
    parser.add_argument("--dataset_revision", type=str, required=True, help="Locked dataset revision hash or tag")
    return parser.parse_args()


def main():
    args = parse_args()

    # Pre-allocation validations
    if args.block_size <= 1:
        raise ValueError("block_size must be greater than 1")
    if args.max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if args.max_tokens % args.block_size != 0:
        raise ValueError("max_tokens must be divisible by block_size")

    tokens_path = Path(args.out_path)
    manifest_path = Path(args.manifest_out)

    if tokens_path.suffix != ".pt":
        raise ValueError("out_path must use the .pt extension")
    if manifest_path.suffix != ".json":
        raise ValueError("manifest_out must use the .json extension")

    if tokens_path.exists() or manifest_path.exists():
        raise FileExistsError(
            "Dataset output already exists. Refusing to overwrite or "
            f"trust unvalidated artifacts: {tokens_path}"
        )

    tokens_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    raw_token_bin = tokens_path.with_suffix(".raw_tokens.bin")
    tmp_token_bin = tokens_path.with_suffix(".raw_tokens.bin.tmp")
    tmp_tokens_path = tokens_path.with_suffix(".pt.tmp")

    # Protect against stale intermediate files
    for intermediate_path in (
        raw_token_bin,
        tmp_token_bin,
        tmp_tokens_path,
    ):
        if intermediate_path.exists():
            raise FileExistsError(
                f"Stale intermediate artifact exists: {intermediate_path}"
            )

    tokens_promoted = False
    manifest_promoted = False

    print(f"[+] Preparing Context-{args.block_size} Token Dataset (Target: {args.max_tokens:,} tokens)...", flush=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_name,
            revision=args.tokenizer_revision,
        )
        tokenizer.model_max_length = 1_000_000
        eos_id = tokenizer.eos_token_id
        if eos_id != LOCKED_ANCHOR_TOKEN_ID:
            raise ValueError(f"Tokenizer EOS token ID ({eos_id}) does not match locked anchor token ({LOCKED_ANCHOR_TOKEN_ID}).")

        print("[+] Streaming dataset from HuggingFace (sample-10BT)...", flush=True)
        dataset = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            name="sample-10BT",
            split="train",
            streaming=True,
            revision=args.dataset_revision,
        )

        total_tokens_written = 0
        block_count = 0
        payload_size = args.block_size - 1
        token_buffer = []

        with open(tmp_token_bin, "wb") as f_out:
            for i, item in enumerate(dataset):
                doc_tokens = tokenizer.encode(item["text"], add_special_tokens=False)
                if not doc_tokens:
                    continue
                doc_tokens.append(eos_id)
                token_buffer.extend(doc_tokens)

                while len(token_buffer) >= payload_size:
                    if total_tokens_written + args.block_size > args.max_tokens:
                        break

                    payload = token_buffer[:payload_size]
                    del token_buffer[:payload_size]

                    block = [LOCKED_ANCHOR_TOKEN_ID, *payload]

                    if len(block) != args.block_size:
                        raise RuntimeError("Internal block-size construction failure")
                    if block[0] != LOCKED_ANCHOR_TOKEN_ID:
                        raise RuntimeError("Internal anchor construction failure")

                    f_out.write(np.asarray(block, dtype=np.int64).tobytes())
                    total_tokens_written += args.block_size
                    block_count += 1

                if total_tokens_written + args.block_size > args.max_tokens:
                    break

                if (i + 1) % 100_000 == 0:
                    print(f"    - Processed {i + 1} docs ({total_tokens_written:,} tokens written)...", flush=True)

        if total_tokens_written != args.max_tokens:
            raise RuntimeError(
                "Dataset ended before the exact locked token target "
                f"was reached: actual={total_tokens_written:,}, expected={args.max_tokens:,}"
            )

        os.replace(tmp_token_bin, raw_token_bin)
        print(f"[✓] Raw binary packed tokens written: {total_tokens_written:,} tokens across {block_count:,} blocks.", flush=True)

        # Raw-byte count validation before mapping
        expected_raw_bytes = total_tokens_written * np.dtype(np.int64).itemsize
        actual_raw_bytes = os.path.getsize(raw_token_bin)
        if actual_raw_bytes != expected_raw_bytes:
            raise ValueError(
                "Raw token byte-count mismatch: "
                f"actual={actual_raw_bytes}, expected={expected_raw_bytes}"
            )

        print("[+] Mapping binary to PyTorch tensor format and validating pre-promotion...", flush=True)
        tokens_mmap = np.memmap(raw_token_bin, dtype=np.int64, mode="r", shape=(total_tokens_written,))
        
        torch.save(torch.from_numpy(tokens_mmap), tmp_tokens_path)

        saved_tokens = torch.load(tmp_tokens_path, map_location="cpu", mmap=True, weights_only=True)

        if saved_tokens.ndim != 1:
            raise ValueError("Generated token artifact must be one-dimensional")
        if saved_tokens.dtype != torch.int64:
            raise TypeError("Generated token artifact must use int64")
        if saved_tokens.numel() != total_tokens_written:
            raise ValueError("Generated token artifact element-count mismatch")

        saved_blocks = saved_tokens.view(block_count, args.block_size)

        # Validate anchors in block batches to preserve memory
        for start in range(0, block_count, 1_000_000):
            end = min(start + 1_000_000, block_count)
            if not torch.all(saved_blocks[start:end, 0] == LOCKED_ANCHOR_TOKEN_ID):
                raise ValueError(f"Anchor validation failed in blocks {start}:{end}")

        # Bounded raw-versus-serialized content verification
        validation_chunk_size = 50_000_000
        for start in range(0, total_tokens_written, validation_chunk_size):
            end = min(start + validation_chunk_size, total_tokens_written)
            raw_chunk = torch.from_numpy(np.asarray(tokens_mmap[start:end], dtype=np.int64))
            if not torch.equal(saved_tokens[start:end], raw_chunk):
                raise ValueError(
                    "Generated PyTorch token artifact differs from raw packed tokens in range "
                    f"{start}:{end}"
                )

        # Release mapped objects deterministically before renaming and deleting files
        del saved_blocks
        del saved_tokens
        del tokens_mmap

        os.replace(tmp_tokens_path, tokens_path)
        tokens_promoted = True
        tokens_sha256 = sha256_file(tokens_path)

        raw_token_bin.unlink()

        manifest = {
            "dataset_name": "HuggingFaceFW/fineweb-edu",
            "dataset_config": "sample-10BT",
            "dataset_revision": args.dataset_revision,
            "tokenizer_name": args.tokenizer_name,
            "tokenizer_revision": args.tokenizer_revision,
            "anchor_token_id": LOCKED_ANCHOR_TOKEN_ID,
            "eos_id": eos_id,
            "block_size": args.block_size,
            "payload_size": payload_size,
            "token_count": total_tokens_written,
            "block_count": block_count,
            "artifact_path": str(tokens_path),
            "artifact_byte_count": int(os.path.getsize(tokens_path)),
            "artifact_format": "pytorch_tensor",
            "dtype": "int64",
            "raw_dtype": "int64",
            "raw_byte_count": actual_raw_bytes,
            "packing_scheme": "one anchor followed by block_size_minus_one continuous corpus tokens",
            "anchor_count": block_count,
            "payload_token_count": (total_tokens_written - block_count),
            "token_count_definition": "final packed tensor elements including one inserted anchor per block",
            "dataset_sha256": tokens_sha256,
        }

        manifest_tmp = manifest_path.with_suffix(".json.tmp")
        try:
            with open(manifest_tmp, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=4, allow_nan=False)
            os.replace(manifest_tmp, manifest_path)
            manifest_promoted = True
        finally:
            if manifest_tmp.exists():
                manifest_tmp.unlink()

        print(f"[✓] Dataset successfully prepared and verified. Saved to {tokens_path}", flush=True)
        print(f"[✓] Manifest written to {manifest_path}", flush=True)

    except Exception as exc:
        print(f"[!] Error preparing dataset: {exc}", flush=True)
        for temporary_path in (
            raw_token_bin,
            tmp_token_bin,
            tmp_tokens_path,
            manifest_path.with_suffix(".json.tmp"),
        ):
            if temporary_path.exists():
                temporary_path.unlink()

        if manifest_promoted and manifest_path.exists():
            manifest_path.unlink()

        if tokens_promoted and tokens_path.exists():
            tokens_path.unlink()

        raise


if __name__ == "__main__":
    main()