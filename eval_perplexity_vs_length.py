# eval_perplexity_vs_length.py
import argparse
import json
import os
import numpy as np
import pandas as pd
import torch

from Base_model import GPT as BaseGPT
from litgpt.config import Config
from SDPE_model import GPT as SDPEGPT


def compute_position_ids(
    input_ids: torch.Tensor, mode: str, mask_tensor: torch.Tensor = None
) -> torch.Tensor:
  """Computes position IDs based on positioning mode."""
  if mode == "sdpe":
    is_frozen = torch.isin(input_ids, mask_tensor)
    is_frozen[:, 0] = True
    is_content = ~is_frozen

    positions = (
        torch.cumsum(is_content.to(torch.int64), dim=-1) - 1
    ).clamp_min(0)

    positions -= positions[:, :1]
    return positions
  elif mode == "uniform":
    t = (
        torch.arange(input_ids.size(1), device=input_ids.device)
        .unsqueeze(0)
        .expand_as(input_ids)
    )
    return torch.floor(0.8822 * t).long()
  elif mode == "random":
    is_frozen = torch.isin(input_ids, mask_tensor)
    is_adv = ~is_frozen
    return (torch.cumsum(is_adv.int(), dim=-1) - 1).clamp_min(0)
  else:  # Standard RoPE
    return (
        torch.arange(input_ids.size(1), device=input_ids.device)
        .unsqueeze(0)
        .expand_as(input_ids)
    )


def expand_rope_cache(model, max_len: int = 2048):
  """Expands RoPE context limits via model configuration setters."""
  model.config.block_size = max_len
  model.max_seq_length = max_len


def resolve_checkpoint(ckpt_path: str) -> str:
  if os.path.exists(ckpt_path):
    return ckpt_path
  model_dir = os.path.dirname(ckpt_path)
  for name in (
      "latest_checkpoint.pth",
      "latest_checkpoint.pth.bak",
      "lit_model.pth",
      "model.pth",
  ):
    alt_path = os.path.join(model_dir, name)
    if os.path.exists(alt_path):
      return alt_path
  return ckpt_path


def evaluate_ppl_vs_length(
    model_name: str = "pythia-160m",
    tokens_path: str = "data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt",
    dict_path: str = "configs/dictionaries/structural_token_ids.pt",
    fixtures_path: str = "eval_fixtures_locked.json",
    baseline_ckpt: str = "out/baseline_run/lit_model.pth",
    sdpe_ckpt: str = "out/sdpe_run/lit_model.pth",
    output_csv: str = "context_extension_perplexity.csv",
    block_size: int = 512,
):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(
      "[+] Evaluating Perplexity vs Sequence Length (T) for"
      f" '{model_name}' on device: {device}"
  )

  # Check for locked fixtures first
  has_fixtures = os.path.exists(fixtures_path)
  locked_docs = []
  if has_fixtures:
    try:
      with open(fixtures_path, "r", encoding="utf-8") as f:
        fixtures = json.load(f)
      locked_docs = fixtures.get("validation_documents_200", [])
      print(
          f"[+] Loaded {len(locked_docs)} locked validation documents from"
          f" {fixtures_path}"
      )
    except Exception as e:
      print(f"[!] Warning: Could not read {fixtures_path} ({e}).")
      has_fixtures = False

  if has_fixtures and not locked_docs:
    raise ValueError(
        f"No validation_documents_200 found in {fixtures_path}"
    )

  if not has_fixtures:
    if not os.path.exists(tokens_path) and os.path.exists("data/fineweb_edu_chunked/train_tokens.pt"):
      tokens_path = "data/fineweb_edu_chunked/train_tokens.pt"
    if os.path.exists(tokens_path):
      tokens = torch.load(tokens_path, map_location="cpu", mmap=True)
      print(f"[+] Loaded token tensor from {tokens_path} for fallback sampling.")
    else:
      tokens = None

  if not os.path.exists(dict_path) and os.path.exists("structural_token_ids.pt"):
    dict_path = "structural_token_ids.pt"

  if not os.path.exists(dict_path):
    raise FileNotFoundError(
        f"Structural dictionary not found: {dict_path}"
    )

  struct_ids = torch.load(
      dict_path,
      map_location=device,
      weights_only=True,
  )
  print(f"[+] Loaded SDPE structural dictionary from {dict_path}")

  eval_lengths = [128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1536]
  num_samples = 20

  runs = {
      "Baseline (Standard RoPE)": (baseline_ckpt, "rope"),
      "Proposed (SDPE Freezing)": (sdpe_ckpt, "sdpe"),
  }

  results = []
  np.random.seed(42)

  for run_name, (ckpt_path, mode) in runs.items():
    resolved_ckpt = resolve_checkpoint(ckpt_path)
    if not os.path.exists(resolved_ckpt):
      print(f"[!] Warning: Checkpoint for {run_name} not found! Skipping.")
      continue

    print(f"\n--- Evaluating {run_name} using checkpoint: {resolved_ckpt} ---")

    config = Config.from_name(model_name)
    config.block_size = block_size

    is_sdpe_model = mode == "sdpe"
    model = (
        SDPEGPT(config).to(device) if is_sdpe_model else BaseGPT(config).to(device)
    )

    checkpoint = torch.load(
        resolved_ckpt,
        map_location=device,
        weights_only=False,
    )
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)

    expand_rope_cache(model, max_len=2048)
    model.eval()

    if not has_fixtures and tokens is not None:
      max_start = max(0, len(tokens) - 2000)
      sample_starts = np.random.randint(0, max_start, size=num_samples)

    for length in eval_lengths:
      losses = []
      l_frozen_list = []
      l_advance_list = []

      if has_fixtures and locked_docs:
        for doc in locked_docs:
          if len(doc) < length + 1:
            continue
          seq = torch.tensor(doc[: length + 1], device=device).unsqueeze(0)
          x = seq[:, :-1]
          y = seq[:, 1:]

          pos_ids = compute_position_ids(x, mode, struct_ids)

          with torch.no_grad():
            logits = (
                model(x, position_ids=pos_ids)
                if is_sdpe_model
                else model(x)
            )
            loss_flat = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1), reduction="none"
            )

            # Class disaggregation classified by input token
            inputs_flat = x.reshape(-1)
            is_frozen_mask = torch.isin(inputs_flat, struct_ids)
            is_frozen_mask[0] = True
            is_advance_mask = ~is_frozen_mask

            losses.append(loss_flat.mean().item())
            if is_frozen_mask.any():
              l_frozen_list.append(loss_flat[is_frozen_mask].mean().item())
            if is_advance_mask.any():
              l_advance_list.append(loss_flat[is_advance_mask].mean().item())

      elif tokens is not None:
        for start_idx in sample_starts:
          end_idx = start_idx + length + 1
          if end_idx > len(tokens):
            continue

          seq = tokens[start_idx:end_idx].to(device)
          x = seq[:-1].unsqueeze(0)
          y = seq[1:].unsqueeze(0)

          with torch.no_grad():
            if is_sdpe_model:
              pos_ids = compute_position_ids(x, mode, struct_ids)
              logits = model(x, position_ids=pos_ids)
            else:
              logits = model(x)

            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )
            losses.append(loss.item())

      mean_loss = np.mean(losses) if losses else np.nan
      perplexity = np.exp(min(mean_loss, 20)) if not np.isnan(mean_loss) else np.nan
      l_frozen = np.mean(l_frozen_list) if l_frozen_list else np.nan
      l_advance = np.mean(l_advance_list) if l_advance_list else np.nan

      results.append({
          "model": run_name,
          "length": length,
          "loss": mean_loss,
          "perplexity": perplexity,
          "l_frozen": l_frozen,
          "l_advance": l_advance,
      })

      print(
          f"[{run_name.split()[0]}] Length T: {length:4d} | Loss:"
          f" {mean_loss:.4f} | Perplexity: {perplexity:.2f}"
      )

  df = pd.DataFrame(results)
  df.to_csv(output_csv, index=False)
  print(f"\n[✓] Context extension evaluation complete. Saved to '{output_csv}'.")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--model_name", type=str, default="pythia-160m")
  parser.add_argument(
      "--tokens_path",
      type=str,
      default="data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt",
  )
  parser.add_argument(
      "--dict_path", type=str, default="configs/dictionaries/structural_token_ids.pt"
  )
  parser.add_argument(
      "--fixtures_path", type=str, default="eval_fixtures_locked.json"
  )
  parser.add_argument(
      "--baseline_ckpt", type=str, default="out/baseline_run/lit_model.pth"
  )
  parser.add_argument(
      "--sdpe_ckpt", type=str, default="out/sdpe_run/lit_model.pth"
  )
  parser.add_argument(
      "--output_csv", type=str, default="context_extension_perplexity.csv"
  )
  parser.add_argument("--block_size", type=int, default=512)
  args = parser.parse_args()

  evaluate_ppl_vs_length(
      model_name=args.model_name,
      tokens_path=args.tokens_path,
      dict_path=args.dict_path,
      fixtures_path=args.fixtures_path,
      baseline_ckpt=args.baseline_ckpt,
      sdpe_ckpt=args.sdpe_ckpt,
      output_csv=args.output_csv,
      block_size=args.block_size,
  )