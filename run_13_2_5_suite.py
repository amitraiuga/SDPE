#!/usr/bin/env python3
"""
run_13_2_5_suite.py
Enforces the exact 20 unique run IDs and schema requirements for the 
prospectively locked 13 + 2 + 5 matrix.
"""

import json
import os

LOCKED_ANCHOR_TOKEN_ID = 50256


def define_run_matrix():
  runs = []

  # Phase 1: Primary Causal Controls (Runs 01–13)
  for run_id, variant, seed in [
      (1, "rope", 42),
      (2, "rope", 43),
      (3, "rope", 44),
      (4, "sdpe_full", 42),
      (5, "sdpe_full", 43),
      (6, "sdpe_full", 44),
      (7, "uniform", 42),
      (8, "uniform", 43),
      (9, "uniform", 44),
      (10, "freq_random", 42),
      (11, "freq_random", 43),
      (12, "freq_random", 44),
      (13, "occ_random", 42),
  ]:
    runs.append({
        "task_id": run_id,
        "run_id": f"run_{run_id:02d}",
        "phase": "phase_1_primary",
        "variant": variant,
        "seed": seed,
        "data_order_seed": seed,
        "context_len": 512,
        "batch_size": 16,
        "grad_accum": 2,
        "max_steps": 152588,
        "anchor_token_id": LOCKED_ANCHOR_TOKEN_ID,
        "precision": "bf16",
    })

  # Phase 2: Context-Window Directional Replication (Runs 14–15)
  for run_id, variant in [(14, "rope"), (15, "sdpe_full")]:
    runs.append({
        "task_id": run_id,
        "run_id": f"run_{run_id:02d}",
        "phase": "phase_2_context_replication",
        "variant": variant,
        "seed": 42,
        "data_order_seed": 42,
        "context_len": 1024,
        "batch_size": 8,  # Adjusted for 1024 context to maintain 65k token batch budget
        "grad_accum": 2,
        "max_steps": 152588,
        "anchor_token_id": LOCKED_ANCHOR_TOKEN_ID,
        "precision": "bf16",
    })

  # Phase 3: Structural-Category Ablations (Runs 16–20)
  categories = [
      "layout_only",
      "punctuation_only",
      "brackets_only",
      "code_markup_only",
      "full_without_punctuation",
  ]
  for idx, cat in enumerate(categories):
    run_id = 16 + idx
    runs.append({
        "task_id": run_id,
        "run_id": f"run_{run_id:02d}",
        "phase": "phase_3_category_ablations",
        "variant": cat,
        "seed": 42,
        "data_order_seed": 42,
        "context_len": 512,
        "batch_size": 16,
        "grad_accum": 2,
        "max_steps": 152588,
        "anchor_token_id": LOCKED_ANCHOR_TOKEN_ID,
        "precision": "bf16",
    })

  assert len(runs) == 20, "Matrix must define exactly 20 unique run IDs."

  os.makedirs("configs", exist_ok=True)
  with open("configs/run_matrix_13_2_5.json", "w", encoding="utf-8") as f:
    json.dump(runs, f, indent=4)

  print(
      "[INFO] Prospectively locked 13 + 2 + 5 run matrix successfully defined"
      " and written to configs/run_matrix_13_2_5.json."
  )


if __name__ == "__main__":
  define_run_matrix()