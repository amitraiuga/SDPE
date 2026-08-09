#!/usr/bin/env python3
"""
preprocess_dictionaries.py
Production-Grade Dictionary Preprocessor for the 13 + 2 + 5 Suite.
Loads the locked structural token dictionary and the training corpus token artifact,
computes true token frequency distributions via strict streaming validation,
derives deterministic quantile frequency strata, executes a rigorous greedy-swap
occurrence-matching search adhering strictly to the preregistered 0.5% tolerance,
validates tokenizer membership, and outputs atomic artifacts and manifests.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from transformers import AutoTokenizer

DICTIONARY_DIR = Path("configs/dictionaries")


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Production Dictionary Preprocessor")
    parser.add_argument("--structural_dict_path", type=str, default=str(DICTIONARY_DIR / "structural_token_ids.pt"))
    parser.add_argument("--tokens_path", type=str, required=True, help="Path to training token artifact (.pt)")
    parser.add_argument("--dataset_manifest_path", type=str, required=True, help="Path to dataset JSON manifest")
    parser.add_argument("--tokenizer_name", type=str, default="gpt2")
    parser.add_argument("--tokenizer_revision", type=str, required=True)
    parser.add_argument("--freq_out_path", type=str, default=str(DICTIONARY_DIR / "s_freq_random.pt"))
    parser.add_argument("--occ_out_path", type=str, default=str(DICTIONARY_DIR / "s_occ_random.pt"))
    parser.add_argument("--manifest_out", type=str, default=str(DICTIONARY_DIR / "random_dictionary_manifest.json"))
    parser.add_argument("--num_strata", type=int, default=10, help="Number of frequency strata for stratified sampling")
    parser.add_argument("--tolerance_pct", type=float, default=0.5, help="Relative occurrence rate tolerance percentage (0.5%)")
    parser.add_argument("--max_search_iterations", type=int, default=50_000, help="Max iterations for occurrence-rate matching search")
    parser.add_argument("--occurrence_scope", type=str, default="packed_tensor_including_inserted_anchors",
                        choices=["packed_tensor_including_inserted_anchors", "payload_tokens_excluding_block_anchors"])
    return parser.parse_args()


def validate_block_anchors(
    tokens: torch.Tensor,
    block_size: int,
    anchor_token_id: int,
    batch_blocks: int = 100_000,
) -> None:
    if tokens.numel() % block_size != 0:
        raise ValueError("Token count is not divisible by block_size")

    num_blocks = tokens.numel() // block_size
    blocks = tokens.view(num_blocks, block_size)

    for start_block in range(0, num_blocks, batch_blocks):
        end_block = min(start_block + batch_blocks, num_blocks)
        if not torch.all(blocks[start_block:end_block, 0] == anchor_token_id):
            raise ValueError(f"Block anchor validation failed in blocks {start_block}:{end_block}")


def count_token_occurrences_streaming(tokens_path: str, valid_vocab_mask: torch.Tensor, chunk_size: int = 50_000_000) -> torch.Tensor:
    """Streams token tensor via mmap to count exact token occurrences with strict validation."""
    vocab_size = valid_vocab_mask.numel()
    counts = torch.zeros(vocab_size, dtype=torch.int64)
    tokens = torch.load(tokens_path, map_location="cpu", mmap=True, weights_only=True)
    total_elements = tokens.numel()

    for start in range(0, total_elements, chunk_size):
        end = min(start + chunk_size, total_elements)
        chunk = tokens[start:end]

        if torch.any(chunk < 0):
            raise ValueError(f"Token artifact contains negative IDs in range {start}:{end}")
        if torch.any(chunk >= vocab_size):
            raise ValueError(f"Token artifact contains IDs outside tokenizer vocabulary range in range {start}:{end}")

        valid_check = valid_vocab_mask[chunk]
        if not torch.all(valid_check):
            raise RuntimeError(f"Token artifact contains IDs not present in tokenizer vocabulary in range {start}:{end}")

        counts.index_add_(0, chunk.to(torch.int64), torch.ones_like(chunk, dtype=torch.int64))

    return counts


def count_payload_occurrences_streaming(
    tokens: torch.Tensor,
    valid_vocab_mask: torch.Tensor,
    block_size: int,
    anchor_token_id: int,
    batch_blocks: int = 100_000,
) -> tuple[torch.Tensor, int]:
    """Streams payload tokens block-batch by block-batch, validating block anchors and counting occurrences safely."""
    if tokens.numel() % block_size != 0:
        raise ValueError("Token count is not divisible by block_size")

    vocab_size = valid_vocab_mask.numel()
    counts = torch.zeros(vocab_size, dtype=torch.int64)

    num_blocks = tokens.numel() // block_size
    blocks = tokens.view(num_blocks, block_size)
    total_payload_tokens = 0

    for start_block in range(0, num_blocks, batch_blocks):
        end_block = min(start_block + batch_blocks, num_blocks)
        block_batch = blocks[start_block:end_block]

        if not torch.all(block_batch[:, 0] == anchor_token_id):
            raise ValueError(f"Block anchor validation failed in blocks {start_block}:{end_block}")

        payload = block_batch[:, 1:].reshape(-1)

        if torch.any(payload < 0):
            raise ValueError("Payload contains negative token IDs")
        if torch.any(payload >= vocab_size):
            raise ValueError("Payload contains out-of-range token IDs")
        if not torch.all(valid_vocab_mask[payload]):
            raise ValueError("Payload contains IDs absent from tokenizer vocabulary")

        counts.index_add_(0, payload.to(torch.int64), torch.ones_like(payload, dtype=torch.int64))
        total_payload_tokens += payload.numel()

    return counts, total_payload_tokens


def main() -> None:
    args = parse_args()

    # Numeric argument validations
    if args.num_strata < 2:
        raise ValueError("num_strata must be at least 2")
    if not 0.0 < args.tolerance_pct < 100.0:
        raise ValueError("tolerance_pct must be in (0, 100)")
    if args.max_search_iterations <= 0:
        raise ValueError("max_search_iterations must be positive")

    structural_dict_path = Path(args.structural_dict_path)
    tokens_path = Path(args.tokens_path)
    dataset_manifest_path = Path(args.dataset_manifest_path)
    freq_out_path = Path(args.freq_out_path)
    occ_out_path = Path(args.occ_out_path)
    manifest_path = Path(args.manifest_out)

    for path in (freq_out_path, occ_out_path, manifest_path):
        if path.exists():
            raise FileExistsError(f"Output artifact already exists: {path}")

    if not structural_dict_path.exists():
        raise FileNotFoundError(f"Structural dictionary not found: {structural_dict_path}")
    if not tokens_path.exists():
        raise FileNotFoundError(f"Training token artifact not found: {tokens_path}")
    if not dataset_manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {dataset_manifest_path}")

    # Verify and enforce required dataset manifest fields
    with open(dataset_manifest_path, "r", encoding="utf-8") as f:
        ds_manifest = json.load(f)

    required_manifest_fields = {
        "dataset_sha256",
        "tokenizer_name",
        "tokenizer_revision",
        "block_size",
        "anchor_token_id",
        "token_count",
        "block_count",
    }
    missing_manifest_fields = required_manifest_fields - set(ds_manifest)
    if missing_manifest_fields:
        raise ValueError(f"Dataset manifest missing required fields: {sorted(missing_manifest_fields)}")

    tokens_sha256 = sha256_file(tokens_path)
    if ds_manifest.get("dataset_sha256") != tokens_sha256:
        raise ValueError("Dataset manifest SHA256 does not match training token artifact SHA256.")

    if ds_manifest.get("tokenizer_name") != args.tokenizer_name:
        raise ValueError("Dataset manifest tokenizer name conflicts with arguments.")

    if ds_manifest.get("tokenizer_revision") != args.tokenizer_revision:
        raise ValueError("Dataset manifest tokenizer revision conflicts with arguments.")

    block_size = int(ds_manifest["block_size"])
    anchor_token_id = int(ds_manifest["anchor_token_id"])
    manifest_token_count = int(ds_manifest["token_count"])
    manifest_block_count = int(ds_manifest["block_count"])

    if block_size <= 1:
        raise ValueError("Dataset manifest block_size must exceed 1")
    if anchor_token_id < 0:
        raise ValueError("Dataset manifest anchor_token_id cannot be negative")

    # Load tokenizer and build exact membership mask
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, revision=args.tokenizer_revision)
    vocab = tokenizer.get_vocab()
    vocab_ids = sorted(set(vocab.values()))
    max_vocab_id = max(vocab_ids)
    padded_vocab_size = max_vocab_id + 1

    valid_vocab_mask = torch.zeros(padded_vocab_size, dtype=torch.bool)
    valid_vocab_mask[torch.tensor(vocab_ids, dtype=torch.long)] = True

    # Load and validate structural token IDs with explicit bounds and duplicate checks before sorting
    structural_ids = torch.load(structural_dict_path, map_location="cpu", weights_only=True)
    if structural_ids.ndim != 1 or structural_ids.numel() == 0:
        raise ValueError("Structural token dictionary must be a non-empty 1D tensor.")
    if structural_ids.dtype != torch.int64:
        structural_ids = structural_ids.to(torch.int64)

    if torch.any(structural_ids < 0):
        raise ValueError("Structural dictionary contains negative token IDs")
    if torch.any(structural_ids >= valid_vocab_mask.numel()):
        raise ValueError("Structural dictionary contains token IDs outside the tokenizer vocabulary range")
    if not torch.all(valid_vocab_mask[structural_ids]):
        raise ValueError("Structural dictionary contains IDs absent from the tokenizer vocabulary")

    if torch.unique(structural_ids).numel() != structural_ids.numel():
        raise ValueError("Structural dictionary contains duplicate token IDs")

    structural_ids = torch.sort(structural_ids).values
    structural_dict_size = int(structural_ids.numel())
    structural_sha256 = sha256_file(structural_dict_path)

    # Load and validate training token artifact
    tokens = torch.load(tokens_path, map_location="cpu", mmap=True, weights_only=True)
    if tokens.ndim != 1:
        raise ValueError("Training token artifact must be a flat 1D tensor.")
    if tokens.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"Training tokens must use integer dtype, got {tokens.dtype}")
    total_token_count = int(tokens.numel())
    if total_token_count == 0:
        raise ValueError("Training token artifact is empty.")

    if total_token_count != manifest_token_count:
        raise ValueError(f"Dataset manifest token count does not match artifact: manifest={manifest_token_count}, actual={total_token_count}")
    if total_token_count % block_size != 0:
        raise ValueError("Training token count is not divisible by the manifest block size")
    actual_block_count = total_token_count // block_size
    if actual_block_count != manifest_block_count:
        raise ValueError(f"Dataset manifest block count does not match artifact: manifest={manifest_block_count}, actual={actual_block_count}")

    # Validate block anchors for both occurrence scopes
    validate_block_anchors(tokens=tokens, block_size=block_size, anchor_token_id=anchor_token_id)

    print(f"[INFO] Computing streaming token frequency counts across {tokens_path}...", flush=True)
    token_counts = count_token_occurrences_streaming(str(tokens_path), valid_vocab_mask)

    # Handle occurrence scope computation safely
    if args.occurrence_scope == "payload_tokens_excluding_block_anchors":
        effective_counts, effective_total = count_payload_occurrences_streaming(
            tokens=tokens,
            valid_vocab_mask=valid_vocab_mask,
            block_size=block_size,
            anchor_token_id=anchor_token_id,
        )
    else:
        effective_counts = token_counts
        effective_total = total_token_count

    if effective_total <= 0:
        raise ValueError("Effective token count is zero.")

    target_occurrences = int(effective_counts[structural_ids].sum().item())
    if target_occurrences <= 0:
        raise ValueError("Structural dictionary has zero occurrences in the corpus under the selected scope.")

    target_occurrence_rate = float(target_occurrences / effective_total)
    print(f"[INFO] Target structural occurrences: {target_occurrences:,} (Rate: {target_occurrence_rate:.6f})", flush=True)

    # Define candidate pool: tokenizer vocab IDs excluding structural tokens
    structural_set = set(structural_ids.tolist())
    candidate_ids = [vid for vid in vocab_ids if vid not in structural_set]
    candidate_tensor = torch.tensor(candidate_ids, dtype=torch.long)

    if candidate_tensor.numel() < structural_dict_size:
        raise ValueError("Candidate pool is smaller than the required dictionary size.")

    # -------------------------------------------------------------
    # 1. Frequency-Stratified Sampling Control (Seed 4200)
    # -------------------------------------------------------------
    print("[INFO] Generating frequency-stratified control (Seed 4200)...", flush=True)
    candidate_counts = effective_counts[candidate_tensor].float()
    log_candidate_counts = torch.log1p(candidate_counts)

    strata_boundaries = torch.quantile(log_candidate_counts, torch.linspace(0, 1, args.num_strata + 1))
    
    if torch.any(strata_boundaries[1:] <= strata_boundaries[:-1]):
        raise RuntimeError("Frequency-stratum boundaries are not strictly increasing (collapsed quantiles).")

    strata_boundaries[0] -= 1e-5
    strata_boundaries[-1] += 1e-5

    candidate_strata = torch.bucketize(log_candidate_counts, strata_boundaries) - 1
    candidate_strata = torch.clamp(candidate_strata, 0, args.num_strata - 1)

    structural_log_counts = torch.log1p(effective_counts[structural_ids].float())
    structural_strata = torch.bucketize(structural_log_counts, strata_boundaries) - 1
    structural_strata = torch.clamp(structural_strata, 0, args.num_strata - 1)

    freq_sampled_ids = []
    freq_generator = torch.Generator(device="cpu")
    freq_generator.manual_seed(4200)

    for stratum_idx in range(args.num_strata):
        required_count = int((structural_strata == stratum_idx).sum().item())
        stratum_candidates = candidate_tensor[candidate_strata == stratum_idx]
        available_count = int(stratum_candidates.numel())

        if available_count < required_count:
            raise RuntimeError(
                f"Stratum {stratum_idx} has insufficient candidates: "
                f"required={required_count}, available={available_count}. "
                "Fail-closed triggered."
            )

        perm = torch.randperm(available_count, generator=freq_generator)
        selected_indices = perm[:required_count]
        freq_sampled_ids.append(stratum_candidates[selected_indices])

    freq_random_dict = torch.cat(freq_sampled_ids).to(torch.int64)

    if freq_random_dict.numel() != structural_dict_size:
        raise RuntimeError("Frequency-stratified sampling produced the wrong size.")
    if torch.unique(freq_random_dict).numel() != structural_dict_size:
        raise RuntimeError("Frequency-stratified sampling produced duplicate IDs.")

    freq_random_dict = torch.sort(freq_random_dict).values

    # -------------------------------------------------------------
    # 2. Occurrence-Rate-Matched Control (Seed 4201 - Deterministic Swap Search)
    # -------------------------------------------------------------
    print("[INFO] Generating occurrence-rate-matched control (Seed 4201 via deterministic swap search)...", flush=True)
    occ_generator = torch.Generator(device="cpu")
    occ_generator.manual_seed(4201)

    initial_perm = torch.randperm(candidate_tensor.numel(), generator=occ_generator)
    current_dict = candidate_tensor[initial_perm[:structural_dict_size]]
    current_dict = torch.sort(current_dict).values

    current_occ = int(effective_counts[current_dict].sum().item())
    best_dict = current_dict.clone()
    best_occ = current_occ
    relative_tolerance = args.tolerance_pct / 100.0
    best_error = abs(current_occ - target_occurrences) / target_occurrences

    iterations_used = 0

    for iteration in range(args.max_search_iterations):
        iterations_used = iteration + 1
        if best_error <= relative_tolerance:
            break

        rem_idx = torch.randint(0, structural_dict_size, (1,), generator=occ_generator).item()
        rem_val = current_dict[rem_idx].item()

        while True:
            add_idx = torch.randint(0, candidate_tensor.numel(), (1,), generator=occ_generator).item()
            add_val = candidate_tensor[add_idx].item()
            if not torch.any(current_dict == add_val):
                break

        new_occ = current_occ - effective_counts[rem_val].item() + effective_counts[add_val].item()
        new_error = abs(new_occ - target_occurrences) / target_occurrences

        if new_error < best_error:
            current_dict[rem_idx] = add_val
            current_dict = torch.sort(current_dict).values
            current_occ = int(new_occ)

            best_dict = current_dict.clone()
            best_occ = current_occ
            best_error = float(new_error)

    if best_error > relative_tolerance:
        raise RuntimeError(
            f"Occurrence-rate matching failed: best_relative_error={best_error:.8f}, "
            f"allowed={relative_tolerance:.8f}. Fail-closed triggered."
        )

    # Independent final recalculation from output dictionary
    occ_random_dict = torch.sort(best_dict.to(torch.int64)).values
    realized_occurrences = int(effective_counts[occ_random_dict].sum().item())
    realized_occurrence_rate = float(realized_occurrences / effective_total)
    final_relative_error = abs(realized_occurrences - target_occurrences) / target_occurrences

    if final_relative_error > relative_tolerance:
        raise RuntimeError(
            "Final occurrence dictionary failed tolerance: "
            f"relative_error={final_relative_error:.8f}, allowed={relative_tolerance:.8f}"
        )

    # -------------------------------------------------------------
    # Comprehensive Validation & Integrity Checks
    # -------------------------------------------------------------
    for name, d_tensor in [("freq_random", freq_random_dict), ("occ_random", occ_random_dict)]:
        if d_tensor.ndim != 1:
            raise RuntimeError(f"Dictionary {name} must be 1D.")
        if d_tensor.dtype != torch.int64:
            raise RuntimeError(f"Dictionary {name} must use int64.")
        if d_tensor.numel() != structural_dict_size:
            raise RuntimeError(f"Dictionary {name} size mismatch: expected {structural_dict_size}, got {d_tensor.numel()}")
        if torch.unique(d_tensor).numel() != d_tensor.numel():
            raise RuntimeError(f"Dictionary {name} contains duplicate IDs.")
        if torch.any(torch.isin(d_tensor, structural_ids)):
            raise RuntimeError(f"Dictionary {name} overlaps with structural token IDs.")
        if not torch.all(valid_vocab_mask[d_tensor]):
            raise RuntimeError(f"Dictionary {name} contains IDs absent from the tokenizer vocabulary.")

    overlap_count = int(torch.isin(freq_random_dict, occ_random_dict).sum().item())

    # -------------------------------------------------------------
    # Atomic Promotion & Manifest Generation
    # -------------------------------------------------------------
    freq_tmp = freq_out_path.with_suffix(".pt.tmp")
    occ_tmp = occ_out_path.with_suffix(".pt.tmp")
    manifest_tmp = manifest_path.with_suffix(".json.tmp")

    for tmp_p in (freq_tmp, occ_tmp, manifest_tmp):
        if tmp_p.exists():
            raise FileExistsError(f"Stale temporary artifact exists: {tmp_p}")

    freq_promoted = False
    occ_promoted = False
    manifest_promoted = False

    try:
        freq_out_path.parent.mkdir(parents=True, exist_ok=True)
        occ_out_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(freq_random_dict, freq_tmp)
        torch.save(occ_random_dict, occ_tmp)

        # Round-trip serialization validation
        validated_freq = torch.load(freq_tmp, map_location="cpu", weights_only=True)
        validated_occ = torch.load(occ_tmp, map_location="cpu", weights_only=True)

        if not torch.equal(validated_freq, freq_random_dict):
            raise RuntimeError("Frequency dictionary failed serialization round-trip validation.")
        if not torch.equal(validated_occ, occ_random_dict):
            raise RuntimeError("Occurrence dictionary failed serialization round-trip validation.")

        freq_sha256 = sha256_file(freq_tmp)
        occ_sha256 = sha256_file(occ_tmp)

        os.replace(freq_tmp, freq_out_path)
        freq_promoted = True
        os.replace(occ_tmp, occ_out_path)
        occ_promoted = True

        manifest = {
            "artifact_type": "random_control_dictionaries",
            "tokenizer_name": args.tokenizer_name,
            "tokenizer_revision": args.tokenizer_revision,
            "structural_dict_path": str(structural_dict_path),
            "structural_dict_sha256": structural_sha256,
            "tokens_path": str(tokens_path),
            "tokens_sha256": tokens_sha256,
            "dataset_manifest_path": str(dataset_manifest_path),
            "structural_token_count": structural_dict_size,
            "control_dictionary_size": structural_dict_size,
            "corpus_token_count": total_token_count,
            "effective_token_count": effective_total,
            "structural_occurrence_count": target_occurrences,
            "occurrence_count_scope": args.occurrence_scope,
            "candidate_pool_size": int(candidate_tensor.numel()),
            "frequency_strata_boundaries": [float(x) for x in strata_boundaries.tolist()],
            "structural_count_by_stratum": [int((structural_strata == i).sum().item()) for i in range(args.num_strata)],
            "frequency_control_count_by_stratum": [
                int((candidate_strata[torch.isin(candidate_tensor, freq_random_dict)] == i).sum().item())
                for i in range(args.num_strata)
            ],
            "frequency_stratified_control": {
                "artifact_path": str(freq_out_path),
                "artifact_sha256": freq_sha256,
                "seed": 4200,
                "num_strata": args.num_strata,
                "sampling_method": "frequency_stratified_without_replacement",
            },
            "occurrence_matched_control": {
                "artifact_path": str(occ_out_path),
                "artifact_sha256": occ_sha256,
                "seed": 4201,
                "target_occurrence_count": target_occurrences,
                "realized_occurrence_count": realized_occurrences,
                "target_occurrence_rate": target_occurrence_rate,
                "realized_occurrence_rate": realized_occurrence_rate,
                "relative_error": final_relative_error,
                "tolerance_pct": args.tolerance_pct,
                "occurrence_search_iterations": iterations_used,
                "occurrence_match_passed": (final_relative_error <= relative_tolerance),
            },
            "dictionary_overlap_count": overlap_count,
        }

        with open(manifest_tmp, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=4, allow_nan=False)

        os.replace(manifest_tmp, manifest_path)
        manifest_promoted = True

        print(f"[✓] Frequency-stratified dictionary generated: {freq_out_path} (SHA256: {freq_sha256})", flush=True)
        print(f"[✓] Occurrence-matched dictionary generated: {occ_out_path} (SHA256: {occ_sha256})", flush=True)
        print(f"[✓] Manifest written: {manifest_path}", flush=True)

    except Exception:
        for tmp_p in (freq_tmp, occ_tmp, manifest_tmp):
            if tmp_p.exists():
                tmp_p.unlink()
        if manifest_promoted and manifest_path.exists():
            manifest_path.unlink()
        if occ_promoted and occ_out_path.exists():
            occ_out_path.unlink()
        if freq_promoted and freq_out_path.exists():
            freq_out_path.unlink()
        raise


if __name__ == "__main__":
    main()