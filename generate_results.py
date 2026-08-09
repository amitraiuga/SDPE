# generate_results.py
import argparse
import os
import subprocess
import sys


def run_command(cmd, description):
  print(f"\n==================================================")
  print(f"[+] {description}")
  print(f"==================================================")
  subprocess.run([sys.executable] + cmd, check=True)
  print(f"[✓] Completed: {description}")


def resolve_checkpoint(model_dir):
  """Finds the active model checkpoint in model_dir, checking latest_checkpoint.pth, latest_checkpoint.pth.bak, lit_model.pth, and model.pth."""
  for ckpt_name in [
      "latest_checkpoint.pth",
      "latest_checkpoint.pth.bak",
      "lit_model.pth",
      "model.pth",
  ]:
    ckpt_path = os.path.join(model_dir, ckpt_name)
    if os.path.exists(ckpt_path):
      return ckpt_path
  raise FileNotFoundError(f"No checkpoint found in {model_dir}")


def main():
  parser = argparse.ArgumentParser(
      description="SDPE Master Post-Run Evaluation & Figure Generator"
  )
  parser.add_argument("--model_name", type=str, default="pythia-160m")
  parser.add_argument("--block_size", type=int, default=512)
  parser.add_argument(
      "--data_path",
      type=str,
      default="data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt",
  )
  parser.add_argument("--baseline_dir", type=str, default="out/baseline_run")
  parser.add_argument("--sdpe_dir", type=str, default="out/sdpe_run")
  parser.add_argument(
      "--fixtures_path", type=str, default="eval_fixtures_locked.json"
  )
  args = parser.parse_args()

  # Fallback token path check for chunked directory
  if not os.path.exists(args.data_path) and os.path.exists(
      "data/fineweb_edu_chunked/train_tokens.pt"
  ):
    args.data_path = "data/fineweb_edu_chunked/train_tokens.pt"

  print(
      f"=== SDPE MASTER POST-RUN EVALUATION ({args.model_name},"
      f" Window={args.block_size}) ==="
  )

  baseline_ckpt = resolve_checkpoint(args.baseline_dir)
  sdpe_ckpt = resolve_checkpoint(args.sdpe_dir)

  # 1. Structural Capacity Trajectory
  if os.path.exists("analyze_context_gain.py"):
    run_command(
        [
            "analyze_context_gain.py",
            "--tokens_path",
            args.data_path,
            "--trained_window",
            str(args.block_size),
        ],
        "Analyzing Dataset Structural Ratio & Generating Position Trajectory"
        " Plot",
    )

  # 2. Perplexity Evaluation
  if os.path.exists("eval_perplexity_vs_length.py"):
    eval_ppl_cmd = [
        "eval_perplexity_vs_length.py",
        "--model_name",
        args.model_name,
        "--tokens_path",
        args.data_path,
        "--baseline_ckpt",
        baseline_ckpt,
        "--sdpe_ckpt",
        sdpe_ckpt,
        "--block_size",
        str(args.block_size),
    ]
    if os.path.exists(args.fixtures_path):
      eval_ppl_cmd.extend(["--fixtures_path", args.fixtures_path])

    run_command(eval_ppl_cmd, "Evaluating Perplexity vs Sequence Length")

  # 3. Context Extension Curve Plot
  if os.path.exists("plot_extension_curves.py"):
    run_command(
        [
            "plot_extension_curves.py",
            "--trained_window",
            str(args.block_size),
        ],
        "Generating Context Window Extension Plot",
    )

  # 4. Training Loss & Metrics Dashboard
  if os.path.exists("plot_metrics.py"):
    run_command(
        [
            "plot_metrics.py",
            "--baseline",
            args.baseline_dir,
            "--sdpe",
            args.sdpe_dir,
        ],
        "Generating Comparative Dashboard",
    )

  if os.path.exists("plot_loss.py"):
    run_command(
        [
            "plot_loss.py",
            "--baseline",
            args.baseline_dir,
            "--sdpe",
            args.sdpe_dir,
        ],
        "Generating Pre-Training Loss Curve Comparison",
    )

  # 5. NIAH Benchmark
  if os.path.exists("eval_niah.py"):
    baseline_niah_cmd = [
        "eval_niah.py",
        "--mode",
        "baseline",
        "--model_dir",
        args.baseline_dir,
        "--output_csv",
        os.path.join(args.baseline_dir, "niah_results.csv"),
        "--model_name",
        args.model_name,
        "--block_size",
        str(args.block_size),
        "--run_id",
        "baseline_300b_run1",
        "--seed",
        "42",
    ]
    sdpe_niah_cmd = [
        "eval_niah.py",
        "--mode",
        "sdpe",
        "--model_dir",
        args.sdpe_dir,
        "--output_csv",
        os.path.join(args.sdpe_dir, "niah_results.csv"),
        "--model_name",
        args.model_name,
        "--block_size",
        str(args.block_size),
        "--run_id",
        "sdpe_300b_run1",
        "--seed",
        "42",
    ]

    if os.path.exists(args.fixtures_path):
      baseline_niah_cmd.extend(["--fixtures_path", args.fixtures_path])
      sdpe_niah_cmd.extend(["--fixtures_path", args.fixtures_path])

    run_command(baseline_niah_cmd, "Running Baseline NIAH Evaluation")
    run_command(sdpe_niah_cmd, "Running SDPE NIAH Evaluation")

  # 6. NIAH Heatmaps Rendering
  if os.path.exists("plot_niah_heatmaps.py"):
    run_command(
        [
            "plot_niah_heatmaps.py",
            "--baseline_csv",
            os.path.join(args.baseline_dir, "niah_results.csv"),
            "--sdpe_csv",
            os.path.join(args.sdpe_dir, "niah_results.csv"),
        ],
        "Rendering NIAH Retrieval Accuracy Heatmaps",
    )

  print("\n==================================================")
  print("[✓] MASTER EVALUATION COMPLETE! ALL FIGURES & TABLES GENERATED.")
  print("==================================================")


if __name__ == "__main__":
  main()