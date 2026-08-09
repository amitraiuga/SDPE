# plot_loss.py
import argparse
import glob
import os
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# Global Matplotlib font configuration for single/comparative loss curves
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14
})


def parse_csv_metrics(csv_path: Path) -> pd.DataFrame:
  """Parses LitGPT metrics.csv without corrupting loss values."""
  try:
    df = pd.read_csv(csv_path)
    step_col = next(
        (c for c in ['step', 'iter', 'global_step'] if c in df.columns), None
    )
    loss_col = next(
        (
            c
            for c in ['train_loss', 'loss', 'loss train', 'val_loss']
            if c in df.columns
        ),
        None,
    )

    if step_col and loss_col:
      df_clean = df[[step_col, loss_col]].dropna()
      df_clean = df_clean.rename(columns={step_col: 'step', loss_col: 'loss'})
      df_clean = df_clean[df_clean['loss'] <= 15.0]
      return df_clean.sort_values('step')
  except Exception as e:
    print(f'[!] Error reading {csv_path}: {e}')
  return pd.DataFrame()


def load_experiment_data(exp_dir: str) -> pd.DataFrame:
  """Recursively scans an experiment directory for metrics CSV files."""
  exp_path = Path(exp_dir)
  csv_files = list(exp_path.glob('**/*metrics.csv')) + list(
      exp_path.glob('**/*.csv')
  )
  for csv_file in csv_files:
    df = parse_csv_metrics(csv_file)
    if not df.empty:
      print(f'[+] Loaded CSV log: {csv_file}')
      return df
  print(f"[!] Warning: No valid log metrics found in '{exp_dir}'")
  return pd.DataFrame()


def plot_single_loss_curve(
    exp_name: str,
    df: pd.DataFrame,
    output_path: str,
    color: str = '#1f77b4',
    smooth_weight: float = 0.85,
):
  """Generates a standalone loss curve plot for a single model run."""
  if df.empty or 'loss' not in df.columns:
    print(f'[!] Cannot plot {exp_name}: Data empty or missing loss column.')
    return

  plt.figure(figsize=(7, 4.2), dpi=300, layout='constrained')

  plt.plot(df['step'], df['loss'], alpha=0.25, color=color)

  df['loss_smooth'] = df['loss'].ewm(alpha=1 - smooth_weight).mean()
  plt.plot(
      df['step'],
      df['loss_smooth'],
      label=f'{exp_name} Loss',
      color=color,
      linewidth=2.0,
  )

  plt.xlabel('Training Step', fontweight='bold')
  plt.ylabel('Loss (Cross-Entropy)', fontweight='bold')
  plt.title(f'Pre-Training Loss Trajectory: {exp_name}', fontweight='bold')
  plt.grid(True, linestyle='--', alpha=0.5)
  plt.legend(loc='upper right')

  plt.savefig(output_path, bbox_inches='tight')
  plt.close()
  print(f'[✓] Individual loss plot saved: {output_path}')


def plot_comparative_loss_curve(
    experiments: dict,
    output_path: str = 'loss_comparison_sdpe_vs_baseline.png',
    smooth_weight: float = 0.85,
):
  """Generates an overlaid comparison loss plot of Baseline vs SDPE."""
  colors = {'Baseline (Standard RoPE)': '#1f77b4', 'Proposed (SDPE)': '#d62728'}

  plt.figure(figsize=(8, 4.5), dpi=300, layout='constrained')
  has_data = False

  for name, exp_dir in experiments.items():
    df = load_experiment_data(exp_dir)
    if df.empty:
      continue

    has_data = True
    c = colors.get(name, '#2ca02c')

    plt.plot(df['step'], df['loss'], alpha=0.22, color=c)

    df['loss_smooth'] = df['loss'].ewm(alpha=1 - smooth_weight).mean()
    plt.plot(
        df['step'], df['loss_smooth'], label=name, color=c, linewidth=2.0
    )

  if not has_data:
    print('[!] Error: No log data available for comparison plot.')
    return

  plt.xlabel('Training Step', fontweight='bold')
  plt.ylabel('Loss (Cross-Entropy)', fontweight='bold')
  plt.title('Pre-Training Loss Comparison: Baseline RoPE vs SDPE', fontweight='bold')
  plt.grid(True, linestyle='--', alpha=0.5)
  plt.legend(loc='upper right')

  plt.savefig(output_path, bbox_inches='tight')
  plt.close()
  print(f'[✓] Comparative loss plot saved: {output_path}')


if __name__ == '__main__':
  parser = argparse.ArgumentParser(
      description='Generate Individual and Comparative Pre-Training Loss Plots.'
  )
  parser.add_argument('--baseline', type=str, default='out/baseline_run')
  parser.add_argument('--sdpe', type=str, default='out/sdpe_run')
  parser.add_argument(
      '--output', type=str, default='loss_comparison_sdpe_vs_baseline.png'
  )
  parser.add_argument('--smooth', type=float, default=0.85)

  args = parser.parse_args()

  exp_map = {}
  if os.path.exists(args.baseline):
    exp_map['Baseline (Standard RoPE)'] = args.baseline
  if os.path.exists(args.sdpe):
    exp_map['Proposed (SDPE)'] = args.sdpe

  if not exp_map:
    for folder in glob.glob('out/*'):
      if os.path.isdir(folder):
        exp_map[os.path.basename(folder)] = folder

  print('\n=== GENERATING 3-SET LOSS PLOTS ===\n')

  if 'Baseline (Standard RoPE)' in exp_map:
    base_df = load_experiment_data(exp_map['Baseline (Standard RoPE)'])
    base_out = os.path.join(
        exp_map['Baseline (Standard RoPE)'], 'baseline_loss_curve.png'
    )
    plot_single_loss_curve(
        'Baseline (Standard RoPE)',
        base_df,
        base_out,
        color='#1f77b4',
        smooth_weight=args.smooth,
    )

  if 'Proposed (SDPE)' in exp_map:
    sdpe_df = load_experiment_data(exp_map['Proposed (SDPE)'])
    sdpe_out = os.path.join(exp_map['Proposed (SDPE)'], 'sdpe_loss_curve.png')
    plot_single_loss_curve(
        'Proposed (SDPE)',
        sdpe_df,
        sdpe_out,
        color='#d62728',
        smooth_weight=args.smooth,
    )

  if exp_map:
    plot_comparative_loss_curve(
        exp_map, output_path=args.output, smooth_weight=args.smooth
    )

  print('\n[✓] All 3 loss plot sets generated successfully!')