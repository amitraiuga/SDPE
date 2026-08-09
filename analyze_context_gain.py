# analyze_context_gain.py
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import torch

# Global Matplotlib font configuration for NeurIPS paper readability
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13,
})


def analyze_dataset_compression(
    tokens_path: str, dict_path: str, trained_window: int = 512
):
  print(f"[+] Loading dataset tokens: {tokens_path}")
  if not os.path.isfile(tokens_path):
    raise FileNotFoundError(f"Token artifact not found: {tokens_path}")

  if not os.path.isfile(dict_path):
    raise FileNotFoundError(f"Structural dictionary not found: {dict_path}")

  tokens = torch.load(tokens_path, map_location="cpu", mmap=True)

  struct_ids = torch.load(
      dict_path,
      map_location="cpu",
      weights_only=True,
  )

  print(
      f"[+] Loaded {len(tokens):,} total tokens and {len(struct_ids):,} structural"
      " token IDs."
  )

  is_structural = torch.isin(tokens[:1_000_000], struct_ids)
  total_sample = len(is_structural)
  num_struct = is_structural.sum().item()
  num_content = total_sample - num_struct

  rho_struct = num_struct / total_sample
  rho_content = num_content / total_sample

  effective_capacity = trained_window / rho_content
  gain_pct = ((effective_capacity - trained_window) / trained_window) * 100

  print("\n==================================================")
  print("EMPIRICAL CONTEXT CAPACITY EXTENSION ANALYSIS")
  print("==================================================")
  print(f"Sample Size Evaluated:     {total_sample:,} tokens")
  print(
      f"Structural Tokens:         {num_struct:,} ({rho_struct * 100:.2f}%)"
  )
  print(
      f"Content Tokens:            {num_content:,} ({rho_content * 100:.2f}%)"
  )
  print(f"Trained Context Window:    {trained_window} tokens")
  print(
      f"SDPE Effective Capacity:   {int(effective_capacity)} tokens"
      f" (+{gain_pct:.2f}% Extension)"
  )
  print("==================================================\n")

  return trained_window, rho_struct


def plot_m_vs_t_curve(
    trained_window: int,
    rho_struct: float,
    output_fig: str = "fig2_position_trajectory.png",
):
  p_max = trained_window - 1  # P_max = 511 for L_train = 512
  T = np.linspace(1, 2048, 500)

  # Position index trajectories: m(T) = max(0, (1 - rho) * T - 1)
  m_rope = np.maximum(0, T - 1)
  m_sdpe_sample = np.maximum(0, (1 - rho_struct) * T - 1)

  plt.figure(figsize=(7.5, 4.2), dpi=300, layout="constrained")

  color_rope = "#d62728"
  color_web = "#2ca02c"

  plt.plot(
      T,
      m_rope,
      label=r"Standard RoPE ($m(T) = T - 1$)",
      color=color_rope,
      linewidth=2.2,
  )
  plt.plot(
      T,
      m_sdpe_sample,
      label=f"Expected SDPE trajectory ({rho_struct * 100:.1f}% structural)",
      color=color_web,
      linewidth=2.2,
  )

  plt.axhline(
      p_max,
      color="black",
      linestyle="--",
      alpha=0.7,
      label=f"Pre-Training Boundary ($P_{{max}} = {p_max}$)",
  )

  # Exact maximum in-range lengths
  t_rope_max = trained_window
  t_sample_max = int(np.floor(trained_window / (1 - rho_struct)))

  plt.scatter([t_rope_max], [p_max], color=color_rope, s=55, zorder=5)
  plt.scatter([t_sample_max], [p_max], color=color_web, s=55, zorder=5)

  gain_sample_pct = ((t_sample_max - trained_window) / trained_window) * 100

  # =========================================================================
  # ORTHOGONAL ELBOW ANNOTATION ARROWS
  # =========================================================================

  # RED (Standard RoPE): Go UP (+230), then turn LEFT (-180)
  plt.annotate(
      f"Standard RoPE Limit\n({t_rope_max} tok)",
      xy=(t_rope_max, p_max),
      xytext=(t_rope_max - 50, p_max + 230),
      arrowprops=dict(
          arrowstyle="->",
          color=color_rope,
          lw=1.3,
          connectionstyle="angle,angleA=0,angleB=90,rad=0",
      ),
      fontsize=9.5,
      fontweight="bold",
      ha="right",
      va="center",
  )

  # GREEN (SDPE Web): Go UP 3X HEIGHT (+690), then turn RIGHT (+140)
  plt.annotate(
      f"SDPE Trajectory Limit\n({t_sample_max} tok, +{gain_sample_pct:.1f}%)",
      xy=(t_sample_max, p_max),
      xytext=(t_sample_max + 50, p_max + 800),
      arrowprops=dict(
          arrowstyle="->",
          color=color_web,
          lw=1.3,
          connectionstyle="angle,angleA=0,angleB=90,rad=0",
      ),
      fontsize=9.5,
      fontweight="bold",
      ha="left",
      va="center",
  )

  plt.xlabel("Physical Sequence Length $T$ (Tokens)", fontweight="bold")
  plt.ylabel("Effective Position Index $m(T)$", fontweight="bold")
  plt.title(
      "Position Index Progression: Standard RoPE vs. SDPE Position Freezing",
      fontweight="bold",
  )
  plt.grid(True, linestyle="--", alpha=0.5)
  plt.legend(loc="upper left")

  # Save to primary output path
  plt.savefig(output_fig, bbox_inches="tight")

  # Save to fallback file as well
  fallback_fig = "sdpe_position_trajectory.png"
  if output_fig != fallback_fig:
    plt.savefig(fallback_fig, bbox_inches="tight")

  plt.close()
  print(f"[✓] Position trajectory plot saved to: {output_fig} (and {fallback_fig})")


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--tokens_path",
      type=str,
      default="data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt",
  )
  parser.add_argument(
      "--dict_path",
      type=str,
      default="configs/dictionaries/structural_token_ids.pt",
  )
  parser.add_argument("--trained_window", type=int, default=512)
  parser.add_argument(
      "--output_fig", type=str, default="fig2_position_trajectory.png"
  )
  args = parser.parse_args()

  tw, rho = analyze_dataset_compression(
      args.tokens_path, args.dict_path, args.trained_window
  )
  plot_m_vs_t_curve(tw, rho, args.output_fig)