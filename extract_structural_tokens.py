#!/usr/bin/env python3
"""
extract_structural_tokens.py

Generates the locked structural-token dictionary from an exact tokenizer
revision. A token is structural only when its independently decoded text is
nonempty and every decoded character belongs to the locked ASCII structural
character set.
"""

import argparse
import hashlib
import json
import os
import string
from pathlib import Path

import torch
from transformers import AutoTokenizer


STRUCTURAL_CHARACTERS = frozenset(
    string.punctuation + " \t\n\r"
)


def sha256_file(
    path: str | Path,
    chunk_size: int = 8 * 1024 * 1024,
) -> str:
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(
            lambda: handle.read(chunk_size),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate the locked structural-token dictionary"
        )
    )

    parser.add_argument(
        "--tokenizer_name",
        default="gpt2",
    )

    parser.add_argument(
        "--tokenizer_revision",
        required=True,
        help="Locked tokenizer revision hash or tag",
    )

    parser.add_argument(
        "--out_path",
        default=(
            "configs/dictionaries/"
            "structural_token_ids.pt"
        ),
    )

    parser.add_argument(
        "--manifest_out",
        default=(
            "configs/dictionaries/"
            "structural_token_ids_manifest.json"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    out_path = Path(args.out_path)
    manifest_path = Path(args.manifest_out)

    if out_path.suffix != ".pt":
        raise ValueError(
            "out_path must use the .pt extension"
        )

    if manifest_path.suffix != ".json":
        raise ValueError(
            "manifest_out must use the .json extension"
        )

    if out_path.exists():
        raise FileExistsError(
            f"Dictionary artifact already exists: {out_path}"
        )

    if manifest_path.exists():
        raise FileExistsError(
            f"Dictionary manifest already exists: "
            f"{manifest_path}"
        )

    out_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_tmp = out_path.with_suffix(".pt.tmp")
    manifest_tmp = manifest_path.with_suffix(
        ".json.tmp"
    )

    for temporary_path in (
        artifact_tmp,
        manifest_tmp,
    ):
        if temporary_path.exists():
            raise FileExistsError(
                f"Stale temporary artifact exists: "
                f"{temporary_path}"
            )

    artifact_promoted = False
    manifest_promoted = False

    try:
        print(
            "[INFO] Loading tokenizer "
            f"{args.tokenizer_name!r} at locked revision "
            f"{args.tokenizer_revision!r}",
            flush=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_name,
            revision=args.tokenizer_revision,
        )

        vocab = tokenizer.get_vocab()

        if not isinstance(vocab, dict) or not vocab:
            raise ValueError(
                "Tokenizer vocabulary is empty or malformed"
            )

        structural_ids = []

        print(
            f"[INFO] Scanning {len(vocab):,} vocabulary entries",
            flush=True,
        )

        for token_id in sorted(set(vocab.values())):
            if not isinstance(token_id, int):
                raise TypeError(
                    "Tokenizer vocabulary contains a "
                    "non-integer token ID"
                )

            if token_id < 0:
                raise ValueError(
                    "Tokenizer vocabulary contains a "
                    "negative token ID"
                )

            decoded = tokenizer.decode(
                [token_id],
                clean_up_tokenization_spaces=False,
                skip_special_tokens=False,
            )

            if (
                decoded
                and all(
                    character in STRUCTURAL_CHARACTERS
                    for character in decoded
                )
            ):
                structural_ids.append(token_id)

        tensor_ids = torch.tensor(
            structural_ids,
            dtype=torch.long,
        )

        tensor_ids = torch.unique(
            tensor_ids,
            sorted=True,
        )

        if tensor_ids.ndim != 1:
            raise RuntimeError(
                "Generated structural dictionary "
                "must be one-dimensional"
            )

        if tensor_ids.dtype != torch.int64:
            raise RuntimeError(
                "Generated structural dictionary "
                "must use int64"
            )

        if tensor_ids.numel() == 0:
            raise RuntimeError(
                "Generated structural dictionary is empty"
            )

        if torch.any(tensor_ids < 0):
            raise RuntimeError(
                "Generated structural dictionary "
                "contains negative IDs"
            )

        maximum_vocab_id = max(vocab.values())

        if torch.any(tensor_ids > maximum_vocab_id):
            raise RuntimeError(
                "Generated structural dictionary contains "
                "an ID outside the tokenizer vocabulary"
            )

        torch.save(
            tensor_ids,
            artifact_tmp,
        )

        validated_ids = torch.load(
            artifact_tmp,
            map_location="cpu",
            weights_only=True,
        )

        if not torch.equal(
            validated_ids,
            tensor_ids,
        ):
            raise RuntimeError(
                "Serialized dictionary failed exact "
                "round-trip validation"
            )

        dictionary_sha256 = sha256_file(
            artifact_tmp
        )

        os.replace(
            artifact_tmp,
            out_path,
        )
        artifact_promoted = True

        manifest = {
            "artifact_type": (
                "structural_token_id_dictionary"
            ),
            "tokenizer_name": args.tokenizer_name,
            "tokenizer_revision": (
                args.tokenizer_revision
            ),
            "classification_rule": (
                "decoded token text is nonempty and "
                "every decoded character belongs to "
                "ASCII punctuation, space, tab, newline, "
                "or carriage return"
            ),
            "structural_character_codepoints": sorted(
                ord(character)
                for character in STRUCTURAL_CHARACTERS
            ),
            "vocabulary_entry_count": len(vocab),
            "structural_token_count": int(
                tensor_ids.numel()
            ),
            "minimum_token_id": int(
                tensor_ids.min().item()
            ),
            "maximum_token_id": int(
                tensor_ids.max().item()
            ),
            "artifact_path": str(out_path),
            "artifact_format": "pytorch_tensor",
            "dtype": "int64",
            "dictionary_sha256": (
                dictionary_sha256
            ),
        }

        with open(
            manifest_tmp,
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                manifest,
                handle,
                indent=4,
                allow_nan=False,
            )

        os.replace(
            manifest_tmp,
            manifest_path,
        )
        manifest_promoted = True

        print(
            "[✓] Structural-token dictionary generated: "
            f"{out_path}",
            flush=True,
        )

        print(
            "[✓] Structural tokens: "
            f"{tensor_ids.numel():,} of "
            f"{len(vocab):,} vocabulary entries",
            flush=True,
        )

        print(
            "[✓] Dictionary SHA256: "
            f"{dictionary_sha256}",
            flush=True,
        )

        print(
            f"[✓] Manifest written: {manifest_path}",
            flush=True,
        )

    except Exception:
        for temporary_path in (
            artifact_tmp,
            manifest_tmp,
        ):
            if temporary_path.exists():
                temporary_path.unlink()

        if (
            manifest_promoted
            and manifest_path.exists()
        ):
            manifest_path.unlink()

        if (
            artifact_promoted
            and out_path.exists()
        ):
            out_path.unlink()

        raise


if __name__ == "__main__":
    main()