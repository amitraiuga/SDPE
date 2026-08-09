# eval_niah.py
import argparse
import json
import os
import pandas as pd
import torch
from transformers import AutoTokenizer

from Base_model import GPT as BaseGPT
from litgpt.config import Config
from SDPE_model import GPT as SDPEGPT

SDPE_DICT_PATH = os.path.abspath(
    "configs/dictionaries/structural_token_ids.pt"
)

ANCHOR_TOKEN_ID = 50256


def compute_position_ids(
    input_ids: torch.Tensor, mode: str, mask_tensor: torch.Tensor = None
) -> torch.Tensor:
  """Computes position IDs based on positioning mode."""
  mode_normalized = mode.lower()
  if mode_normalized == "sdpe":
    is_frozen = torch.isin(input_ids, mask_tensor)
    is_frozen[:, 0] = True
    is_content = ~is_frozen

    positions = (
        torch.cumsum(is_content.to(torch.int64), dim=-1) - 1
    ).clamp_min(0)

    positions -= positions[:, :1]
    return positions
  else:  # Standard RoPE / baseline
    return (
        torch.arange(input_ids.size(1), device=input_ids.device)
        .unsqueeze(0)
        .expand_as(input_ids)
    )


def expand_rope_cache(model, max_len: int = 2048):
  """Expands RoPE context limits via model configuration setters."""
  model.config.block_size = max_len
  model.max_seq_length = max_len


def generate_greedy(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 8,
    mode: str = "baseline",
    struct_ids: torch.Tensor = None,
) -> torch.Tensor:
  curr_ids = input_ids.clone()
  mode_normalized = mode.lower()
  uses_explicit_positions = mode_normalized == "sdpe"

  for _ in range(max_new_tokens):
    if uses_explicit_positions:
      pos_ids = compute_position_ids(curr_ids, mode_normalized, struct_ids)
      logits = model(curr_ids, position_ids=pos_ids)
    else:
      logits = model(curr_ids)

    next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
    curr_ids = torch.cat([curr_ids, next_token], dim=1)

  return curr_ids[:, input_ids.size(1) :]


def run_niah_eval(
    model_dir: str,
    mode: str,
    output_csv: str,
    run_id: str,
    seed: int,
    fixtures_path: str = "eval_fixtures_locked.json",
    model_name: str = "pythia-160m",
    tokenizer_name: str = "openai-community/gpt2",
    tokenizer_revision: str = "11c5a3d5811f50298f278a704980280950aedb10",
    block_size: int = 512,
    train_context: int = 512,
    model_variant: str = None,
):
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  mode_normalized = mode.lower()
  if mode_normalized == "rope":
    mode_normalized = "baseline"

  if model_variant is None:
    model_variant = "rope" if mode_normalized in ["baseline", "rope"] else "sdpe_full"

  print(
      f"[+] Running NIAH evaluation for '{mode_normalized.upper()}' ({model_name}) on"
      f" device: {device}"
  )

  tokenizer = AutoTokenizer.from_pretrained(
      tokenizer_name,
      revision=tokenizer_revision,
  )

  config = Config.from_name(model_name)
  config.block_size = block_size

  uses_explicit_positions = mode_normalized == "sdpe"
  model = (
      SDPEGPT(config).to(device)
      if uses_explicit_positions
      else BaseGPT(config).to(device)
  )

  resolved_ckpt = None
  for name in (
      "latest_checkpoint.pth",
      "latest_checkpoint.pth.bak",
      "lit_model.pth",
      "model.pth",
  ):
    alt_path = os.path.join(model_dir, name)
    if os.path.exists(alt_path):
      resolved_ckpt = alt_path
      break

  if resolved_ckpt is None:
    raise FileNotFoundError(f"No checkpoint found in {model_dir}")

  checkpoint = torch.load(
      resolved_ckpt,
      map_location=device,
      weights_only=False,
  )
  state_dict = (
      checkpoint["model"]
      if "model" in checkpoint
      else checkpoint
  )
  model.load_state_dict(state_dict, strict=True)
  print(f"[+] Loaded trained checkpoint strictly: {resolved_ckpt}")

  actual_checkpoint_step = checkpoint.get("step")
  if actual_checkpoint_step is None:
    raise ValueError("Checkpoint does not contain a training step.")

  expand_rope_cache(model, max_len=2048)
  model.eval()

  if uses_explicit_positions:
    if not os.path.isfile(SDPE_DICT_PATH):
      raise FileNotFoundError(
          f"Structural dictionary not found: {SDPE_DICT_PATH}"
      )
    struct_ids = torch.load(
        SDPE_DICT_PATH,
        map_location=device,
        weights_only=True,
    )
    print(f"[+] Loaded SDPE dictionary ({len(struct_ids)} structural IDs)")
  else:
    struct_ids = None

  # Check for locked NIAH fixtures
  has_fixtures = os.path.exists(fixtures_path)
  niah_docs = []
  eval_depths = []
  if has_fixtures:
    try:
      with open(fixtures_path, "r", encoding="utf-8") as f:
        fixtures = json.load(f)
      niah_docs = fixtures.get("niah_background_documents_25", [])
      eval_depths = fixtures.get("depths")
      print(
          f"[+] Loaded {len(niah_docs)} locked NIAH background documents from"
          f" {fixtures_path}"
      )
    except Exception as e:
      print(f"[!] Warning: Could not read {fixtures_path} ({e}).")
      has_fixtures = False

  if not niah_docs:
    raise ValueError(
        f"No niah_background_documents_25 found in {fixtures_path}"
    )

  if not eval_depths:
    raise ValueError(
        "Locked fixtures must contain a nonempty depths list"
    )

  eval_lengths = [512, 1024]
  results = []

  # Full multi-needle evaluation over locked fixtures
  for length in eval_lengths:
    for doc_item in niah_docs:
      doc_idx = doc_item["doc_id"]
      bg_text = doc_item.get("background_text", "")
      needles = doc_item.get("needles_4", [])

      for needle_item in needles:
        key_str = needle_item["key"]
        val_str = needle_item["value"]
        needle_text = f" The secret passkey for {key_str} is {val_str}. "
        question_text = (
            f"\n\nWhat is the secret passkey for {key_str}? The secret"
            " passkey is "
        )

        filler_tokens = tokenizer.encode(bg_text)
        needle_tokens = tokenizer.encode(needle_text)
        question_tokens = tokenizer.encode(question_text)

        total_needed = (
            length
            - 1
            - len(needle_tokens)
            - len(question_tokens)
        )
        if total_needed <= 0:
          continue

        num_repeats = (total_needed // len(filler_tokens)) + 1
        full_haystack = (filler_tokens * num_repeats)[:total_needed]

        for depth in eval_depths:
          insert_idx = int((depth / 100.0) * len(full_haystack))
          prompt_tokens = (
              [ANCHOR_TOKEN_ID]
              + full_haystack[:insert_idx]
              + needle_tokens
              + full_haystack[insert_idx:]
              + question_tokens
          )
          input_ids = torch.tensor([prompt_tokens], device=device)

          with torch.no_grad():
            gen_tokens = generate_greedy(
                model,
                input_ids,
                max_new_tokens=8,
                mode=mode_normalized,
                struct_ids=struct_ids,
            )
            gen_text = tokenizer.decode(gen_tokens[0].cpu().tolist())
            success = 1 if val_str in gen_text else 0

            results.append({
                "run_id": run_id,
                "seed": seed,
                "train_context": train_context,
                "model_variant": model_variant,
                "checkpoint_step": actual_checkpoint_step,
                "length": length,
                "document_id": doc_idx,
                "depth": depth,
                "needle_id": key_str,
                "exact_match": success,
                "gen_text": gen_text.strip(),
            })

  output_parent = os.path.dirname(
      os.path.abspath(output_csv)
  )
  os.makedirs(output_parent, exist_ok=True)
  pd.DataFrame(results).to_csv(output_csv, index=False)
  print(f"[✓] Saved NIAH evaluation results: {output_csv}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--mode",
      type=str,
      choices=["baseline", "sdpe", "rope"],
      required=True,
  )
  parser.add_argument("--model_dir", type=str, required=True)
  parser.add_argument("--output_csv", type=str, required=True)
  parser.add_argument(
      "--fixtures_path", type=str, default="eval_fixtures_locked.json"
  )
  parser.add_argument("--model_name", type=str, default="pythia-160m")
  parser.add_argument("--tokenizer_name", type=str, default="openai-community/gpt2")
  parser.add_argument("--tokenizer_revision", type=str, default="11c5a3d5811f50298f278a704980280950aedb10")
  parser.add_argument("--block_size", type=int, default=512)
  parser.add_argument("--run_id", type=str, required=True)
  parser.add_argument("--seed", type=int, required=True)
  parser.add_argument("--train_context", type=int, default=512)
  parser.add_argument("--model_variant", type=str, default=None)
  args = parser.parse_args()

  run_niah_eval(
      model_dir=args.model_dir,
      mode=args.mode,
      output_csv=args.output_csv,
      run_id=args.run_id,
      seed=args.seed,
      fixtures_path=args.fixtures_path,
      model_name=args.model_name,
      tokenizer_name=args.tokenizer_name,
      tokenizer_revision=args.tokenizer_revision,
      block_size=args.block_size,
      train_context=args.train_context,
      model_variant=args.model_variant,
  )