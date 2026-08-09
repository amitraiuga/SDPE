# plot_extension_curves.py
import argparse
import os
import matplotlib.pyplot as plt
import pandas as pd

# Global Matplotlib font configuration for NeurIPS paper readability
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
})


def plot_extension_curves(
    csv_path: str = "context_extension_perplexity.csv",
    output_png: str = "context_window_extension_benchmark.png",
    trained_window: int = 512,
):
  if not os.path.exists(csv_path):
    print(f"[!] Error: {csv_path} not found. Run evaluation first.")
    return

  df = pd.read_csv(csv_path)

  # Compact figsize (11x3.8) prevents text compression when scaled in LaTeX
  fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=300, layout="constrained")
  colors = {
      "Baseline (Standard RoPE)": "#1f77b4",
      "Proposed (SDPE Freezing)": "#d62728",
  }

  for model_name, group in df.groupby("model"):
    group = group.sort_values("length")
    c = colors.get(model_name, "#2ca02c")

    axes[0].plot(
        group["length"],
        group["loss"],
        marker="o",
        linewidth=2.0,
        label=model_name,
        color=c,
    )
    axes[1].plot(
        group["length"],
        group["perplexity"],
        marker="s",
        linewidth=2.0,
        label=model_name,
        color=c,
    )

  axes[0].axvline(
      trained_window,
      color="black",
      linestyle="--",
      alpha=0.7,
      label=f"Trained Bound ($M_{{max}} = {trained_window}$)",
  )
  axes[1].axvline(
      trained_window,
      color="black",
      linestyle="--",
      alpha=0.7,
      label=f"Trained Bound ($M_{{max}} = {trained_window}$)",
  )

  axes[0].set_title(
      rf"Out-of-Context Loss ($T > {trained_window}$)",
      fontweight="bold",
  )
  axes[0].set_xlabel("Physical Sequence Length $T$ (Tokens)")
  axes[0].set_ylabel("Cross-Entropy Loss")
  axes[0].grid(True, linestyle="--", alpha=0.5)
  axes[0].legend()

  axes[1].set_title("Out-of-Context Perplexity Stability", fontweight="bold")
  axes[1].set_xlabel("Physical Sequence Length $T$ (Tokens)")
  axes[1].set_ylabel(r"Perplexity $\exp(\mathrm{Loss})$")
  axes[1].grid(True, linestyle="--", alpha=0.5)
  axes[1].legend()

  plt.suptitle(
      "Zero-Shot Context Extension: Baseline RoPE vs SDPE Position Freezing",
      fontweight="bold",
  )

  plt.savefig(output_png, bbox_inches="tight")
  plt.close()
  print(f"[✓] Context extension benchmark plot saved to: {output_png}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--csv_path", default="context_extension_perplexity.csv"
  )
  parser.add_argument(
      "--output_png", default="context_window_extension_benchmark.png"
  )
  parser.add_argument("--trained_window", type=int, default=512)
  args = parser.parse_args()

  plot_extension_curves(args.csv_path, args.output_png, args.trained_window)