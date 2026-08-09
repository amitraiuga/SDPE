# plot_niah_heatmaps.py
import argparse
import os
import matplotlib.pyplot as plt
import pandas as pd

# Global Matplotlib font configuration for NeurIPS paper readability
plt.rcParams.update({
    "font.size": 12,          # Base font size
    "axes.labelsize": 11,     # Axis label font size
    "axes.titlesize": 12,     # Subplot title font size
    "xtick.labelsize": 10,    # Tick label size
    "ytick.labelsize": 10,
    "figure.titlesize": 13,
})


def plot_niah_heatmaps(baseline_csv: str, sdpe_csv: str, output_path: str):
  """Generates side-by-side NIAH retrieval accuracy heatmaps."""
  df_base = pd.read_csv(baseline_csv)
  df_sdpe = pd.read_csv(sdpe_csv)

  pivot_base = df_base.pivot_table(
      index="depth",
      columns="length",
      values="exact_match",
      aggfunc="mean",
  ).sort_index().sort_index(axis=1)

  pivot_sdpe = df_sdpe.pivot_table(
      index="depth",
      columns="length",
      values="exact_match",
      aggfunc="mean",
  ).reindex(
      index=pivot_base.index,
      columns=pivot_base.columns,
  )

  lengths = pivot_base.columns.tolist()
  depths = pivot_base.index.tolist()

  # Compact figsize (11x3.8) prevents text compression in LaTeX
  fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=300, layout="constrained")

  im0 = axes[0].imshow(
      pivot_base.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto"
  )
  axes[0].set_title("Baseline (Standard RoPE)", fontweight="bold")
  axes[0].set_xticks(range(len(lengths)))
  axes[0].set_xticklabels(lengths)
  axes[0].set_yticks(range(len(depths)))
  axes[0].set_yticklabels([f"{d}%" for d in depths])
  axes[0].set_xlabel("Sequence Length (Tokens)", fontweight="bold")
  axes[0].set_ylabel("Needle Depth (%)", fontweight="bold")

  im1 = axes[1].imshow(
      pivot_sdpe.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto"
  )
  axes[1].set_title("Proposed (SDPE Freezing)", fontweight="bold")
  axes[1].set_xticks(range(len(lengths)))
  axes[1].set_xticklabels(lengths)
  axes[1].set_yticks(range(len(depths)))
  axes[1].set_yticklabels([f"{d}%" for d in depths])
  axes[1].set_xlabel("Sequence Length (Tokens)", fontweight="bold")

  cbar = fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
  cbar.set_label("Retrieval Accuracy (1 = Pass, 0 = Fail)", fontsize=10, fontweight="bold")
  cbar.ax.tick_params(labelsize=9)

  plt.suptitle(
      "Needle In A Haystack (NIAH) Context Retrieval Heatmap",
      fontweight="bold",
  )

  plt.savefig(output_path, bbox_inches="tight")
  plt.close()
  print(f"[✓] NIAH retrieval heatmap saved to: {output_path}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--baseline_csv", default="out/baseline_run/niah_results.csv"
  )
  parser.add_argument("--sdpe_csv", default="out/sdpe_run/niah_results.csv")
  parser.add_argument("--output", default="fig4_niah_heatmaps.png")
  args = parser.parse_args()

  if os.path.exists(args.baseline_csv) and os.path.exists(args.sdpe_csv):
    plot_niah_heatmaps(args.baseline_csv, args.sdpe_csv, args.output)
  else:
    print("[!] Error: CSV result files not found. Run eval_niah.py first.")