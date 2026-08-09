# scripts/task_dispatcher.py
import argparse
import json
import os
import subprocess
import sys

LOCK_TAG = "sdpe-10b-contract-v1.0"
LOCKED_ANCHOR_TOKEN_ID = 50256

EXPECTED_RUNS = {
    1: ("rope", 42, 512),
    2: ("rope", 43, 512),
    3: ("rope", 44, 512),
    4: ("sdpe_full", 42, 512),
    5: ("sdpe_full", 43, 512),
    6: ("sdpe_full", 44, 512),
    7: ("uniform", 42, 512),
    8: ("uniform", 43, 512),
    9: ("uniform", 44, 512),
    10: ("freq_random", 42, 512),
    11: ("freq_random", 43, 512),
    12: ("freq_random", 44, 512),
    13: ("occ_random", 42, 512),
    14: ("rope", 42, 1024),
    15: ("sdpe_full", 42, 1024),
    16: ("layout_only", 42, 512),
    17: ("punctuation_only", 42, 512),
    18: ("brackets_only", 42, 512),
    19: ("code_markup_only", 42, 512),
    20: ("full_without_punctuation", 42, 512),
}


def require_locked_value(name, value):
  if not isinstance(value, str):
    raise ValueError(f"Locked value {name} must be a string")

  value = value.strip()
  if not value:
    raise ValueError(f"Missing locked value: {name}")

  upper = value.upper()
  if (
      "PLACEHOLDER" in upper
      or "POPULATED_IN_PHASE" in upper
      or value.startswith("<")
      or value.startswith("&lt;")
      or value.startswith("&amp;lt;")
      or value.startswith("&amp;amp;lt;")
  ):
    raise ValueError(f"Unresolved locked value for {name}: {value!r}")

  return value


def require_sha256(name, value):
  value = require_locked_value(name, value)
  if len(value) != 64:
    raise ValueError(f"{name} must contain exactly 64 hexadecimal characters")
  if any(char not in "0123456789abcdefABCDEF" for char in value):
    raise ValueError(f"{name} is not a valid SHA256 digest: {value!r}")
  return value.lower()


def git_output(*cmd_args):
  result = subprocess.run(
      ["git", *cmd_args],
      check=True,
      capture_output=True,
      text=True,
  )
  return result.stdout.strip()


def validate_repository_state(source_commit):
  if git_output("status", "--porcelain"):
    raise RuntimeError("Repository must be clean before dispatch.")

  current_head = git_output("rev-parse", "HEAD")
  tagged_commit = git_output("rev-parse", f"{LOCK_TAG}^{{}}")

  if current_head != tagged_commit:
    raise RuntimeError(
        f"HEAD does not match the locked execution tag: "
        f"HEAD={current_head}, tagged_commit={tagged_commit}"
    )

  ancestor_check = subprocess.run(
      ["git", "merge-base", "--is-ancestor", source_commit, tagged_commit],
      check=False,
  )
  if ancestor_check.returncode != 0:
    raise RuntimeError(
        "Locked source commit is not an ancestor of the tagged execution commit."
    )


def load_and_validate_matrix():
  matrix_path = "configs/run_matrix_13_2_5.json"
  if not os.path.isfile(matrix_path):
    raise FileNotFoundError(f"Locked run matrix not found: {matrix_path}")

  with open(matrix_path, "r", encoding="utf-8") as f:
    runs = json.load(f)

  if not isinstance(runs, list) or len(runs) != 20:
    raise ValueError("Locked matrix must contain exactly 20 runs.")

  by_task = {}
  seen_run_ids = set()

  required_fields = {
      "task_id",
      "run_id",
      "variant",
      "seed",
      "data_order_seed",
      "context_len",
      "batch_size",
      "grad_accum",
      "max_steps",
      "anchor_token_id",
      "precision",
      "phase",
  }

  for run in runs:
    tid = run.get("task_id")
    if not isinstance(tid, int) or not (1 <= tid <= 20):
      raise ValueError(f"Invalid task_id in matrix: {tid!r}")
    if tid in by_task:
      raise ValueError(f"Duplicate task_id found in matrix: {tid}")

    missing = required_fields - set(run)
    if missing:
      raise ValueError(f"Task {tid} is missing locked fields: {sorted(missing)}")

    run_id = require_locked_value(f"task_{tid}.run_id", run.get("run_id"))
    if run_id in seen_run_ids:
      raise ValueError(f"Duplicate run_id: {run_id}")
    seen_run_ids.add(run_id)

    expected_phase = (
        "phase_1_primary"
        if tid <= 13
        else (
            "phase_2_context_replication"
            if tid <= 15
            else "phase_3_category_ablations"
        )
    )
    if run["phase"] != expected_phase:
      raise ValueError(
          f"Task {tid} has phase {run['phase']!r}; expected {expected_phase!r}"
      )

    if run["max_steps"] != 152588:
      raise ValueError(f"Task {tid} must use exactly 152,588 steps")
    if run["grad_accum"] != 2:
      raise ValueError(f"Task {tid} must use grad_accum=2")

    expected_batch = 16 if run["context_len"] == 512 else 8
    if run["batch_size"] != expected_batch:
      raise ValueError(f"Task {tid} must use batch_size={expected_batch}")
    if run["precision"] != "bf16":
      raise ValueError(f"Task {tid} must use precision='bf16'")

    if run["data_order_seed"] != run["seed"]:
      raise ValueError(
          f"Task {tid} must use data_order_seed={run['seed']} to match training"
          f" Seed {run['seed']}"
      )
    if run["anchor_token_id"] != LOCKED_ANCHOR_TOKEN_ID:
      raise ValueError(f"Task {tid} must use anchor_token_id={LOCKED_ANCHOR_TOKEN_ID}")

    expected_variant, expected_seed, expected_context = EXPECTED_RUNS[tid]
    actual = (run.get("variant"), run.get("seed"), run.get("context_len"))
    expected = (expected_variant, expected_seed, expected_context)

    if actual != expected:
      raise ValueError(
          f"Task {tid} violates the locked matrix: got={actual},"
          f" expected={expected}"
      )

    by_task[tid] = run

  if set(by_task) != set(range(1, 21)):
    raise ValueError("Matrix task IDs must span precisely 1 through 20.")

  return by_task


def load_artifact_manifest():
  manifest_path = "artifact_hashes.json"
  if not os.path.isfile(manifest_path):
    raise FileNotFoundError(
        f"Artifact manifest not found: {manifest_path}. Run Phase 0 first."
    )

  with open(manifest_path, "r", encoding="utf-8") as handle:
    artifacts = json.load(handle)

  dataset_sha256 = require_sha256(
      "dataset_sha256", artifacts.get("dataset_sha256", "")
  )
  source_commit = require_locked_value(
      "source_commit", artifacts.get("source_commit", "")
  )
  return dataset_sha256, source_commit


def main():
  if len(sys.argv) < 2:
    print("Usage: python task_dispatcher.py <task_id (1-20)>")
    sys.exit(1)

  try:
    task_id = int(sys.argv[1])
  except ValueError:
    print(f"Error: task_id must be an integer, got '{sys.argv[1]}'")
    sys.exit(1)

  by_task = load_and_validate_matrix()
  dataset_sha256, source_commit = load_artifact_manifest()
  validate_repository_state(source_commit)

  if task_id not in by_task:
    raise ValueError(f"Task ID {task_id} not found in validated run matrix.")

  run_info = by_task[task_id]

  # GPU Discovery Validation
  visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
  gpu_ids = [item.strip() for item in visible_devices.split(",") if item.strip()]
  if len(gpu_ids) != 4:
    raise ValueError(
        f"Expected exactly four visible GPUs, found {len(gpu_ids)}:"
        f" {visible_devices!r}"
    )
  nproc_node = 4

  block_size = run_info["context_len"]
  expected_positions = (
      run_info["batch_size"]
      * run_info["grad_accum"]
      * nproc_node
      * block_size
  )
  if expected_positions != 65536:
    raise ValueError(
        "Processed-position batch calculation error: expected 65,536, got"
        f" {expected_positions}."
    )

  out_dir = (
      "out/supporting_suite/"
      f"{run_info['run_id']}_{run_info['variant']}_s{run_info['seed']}"
  )

  if os.path.exists(out_dir):
    has_checkpoint = any(
        os.path.exists(os.path.join(out_dir, name))
        for name in ("latest_checkpoint.pth", "latest_checkpoint.pth.bak")
    )
    if not has_checkpoint and os.listdir(out_dir):
      raise RuntimeError(
          f"Nonempty output directory without a valid resumable checkpoint:"
          f" {out_dir}"
      )
  else:
    os.makedirs(out_dir, exist_ok=True)

  print(
      f"[INFO] Dispatching Task {task_id:02d} | Run ID: {run_info['run_id']} |"
      f" Variant: {run_info['variant']} | Seed: {run_info['seed']} | Context:"
      f" {block_size}"
  )

  # Use context-specific dataset path
  data_path = f"data/fineweb_edu_10B/ctx{block_size}/train_tokens_ctx{block_size}.pt"

  cmd = [
      "torchrun",
      "--standalone",
      f"--nproc_per_node={nproc_node}",
      "train_sdpe_ddp_resumable.py",
      "--data_path",
      data_path,
      "--dataset_sha256",
      dataset_sha256,
      "--out_dir",
      out_dir,
      "--model_name",
      "pythia-160m",
      "--block_size",
      str(block_size),
      "--max_steps",
      str(run_info["max_steps"]),
      "--batch_size",
      str(run_info["batch_size"]),
      "--grad_accum",
      str(run_info["grad_accum"]),
      "--seed",
      str(run_info["seed"]),
      "--data_order_seed",
      str(run_info["data_order_seed"]),
      "--anchor_token_id",
      str(run_info["anchor_token_id"]),
      "--run_id",
      run_info["run_id"],
      "--source_commit",
      source_commit,
      "--expected_processed_positions_per_step",
      str(expected_positions),
      "--position_mode",
      run_info["variant"],
      "--precision",
      run_info["precision"],
  ]

  # Position Artifact Validation & Injection
  if run_info["variant"] != "rope":
    pos_path = require_locked_value(
        f"task_{task_id}.position_path", run_info.get("position_path")
    )
    pos_sha = require_sha256(
        f"task_{task_id}.position_artifact_sha256",
        run_info.get("position_artifact_sha256"),
    )

    if not os.path.isfile(pos_path):
      raise FileNotFoundError(f"Position artifact not found: {pos_path}")

    cmd.extend([
        "--sdpe_pos_path",
        pos_path,
        "--position_artifact_sha256",
        pos_sha,
    ])
  else:
    if run_info.get("position_path"):
      raise ValueError(f"RoPE task {task_id} must not define position_path")
    if run_info.get("position_artifact_sha256"):
      raise ValueError(
          f"RoPE task {task_id} must not define a position checksum"
      )

  child_env = os.environ.copy()
  child_env["PYTHONHASHSEED"] = str(run_info["seed"])

  print("[CMD] " + subprocess.list2cmdline(cmd), flush=True)
  result = subprocess.run(cmd, check=False, env=child_env)

  if result.returncode != 0:
    raise RuntimeError(
        f"Training process failed with return code {result.returncode}"
    )


if __name__ == "__main__":
  main()