# plot_metrics.py
import argparse
import glob
import os
import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Global Matplotlib font configuration for NeurIPS paper readability
plt.rcParams.update({
    'font.size': 12,          # Base font size
    'axes.labelsize': 12,     # Axis label font size
    'axes.titlesize': 13,     # Subplot title font size
    'xtick.labelsize': 11,    # Tick label size
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.titlesize': 14
})


def parse_csv_metrics(csv_path: Path) -> pd.DataFrame:
    """Parses LitGPT metrics.csv cleanly without corrupting loss values."""
    try:
        df = pd.read_csv(csv_path)
        if 'step' in df.columns and 'train_loss' in df.columns:
            df = df[df['train_loss'] <= 15.0]
            return df.sort_values('step')
    except Exception as e:
        print(f'[!] Error reading {csv_path}: {e}')
    return pd.DataFrame()


def parse_text_log(log_path: Path) -> pd.DataFrame:
    """Parses stdout/Slurm log files for step, loss, same-pos rate, speed, and grad_norm entries."""
    records = []
    train_pattern = re.compile(
        r'(?:step|iter)\s*(\d+).*?Loss:?\s*([\d\.]+)(?:.*?Same-Pos\s*Rate:?\s*([\d\.]+)%)?(?:.*?Speed:?\s*([\d\.]+))?(?:.*?GradNorm:?\s*([\d\.]+))?',
        re.IGNORECASE,
    )

    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            t_match = train_pattern.search(line)
            if t_match:
                current_step = int(t_match.group(1))
                loss_val = float(t_match.group(2))
                same_pos_val = (
                    float(t_match.group(3)) if t_match.group(3) is not None else np.nan
                )
                speed_val = (
                    float(t_match.group(4)) if t_match.group(4) is not None else np.nan
                )
                gnorm_val = (
                    float(t_match.group(5)) if t_match.group(5) is not None else np.nan
                )
                if loss_val <= 15.0:
                    records.append({
                        'step': current_step,
                        'train_loss': loss_val,
                        'step_same_position_rate_pct': same_pos_val,
                        'global_processed_positions_per_sec': speed_val,
                        'grad_norm': gnorm_val,
                    })

    if records:
        df = pd.DataFrame(records)
        return df.groupby('step', as_index=False).first().sort_values('step')
    return pd.DataFrame()


def load_experiment_data(exp_dir: str) -> pd.DataFrame:
    """Recursively finds CSV or text logs in an experiment output folder."""
    exp_path = Path(exp_dir)

    for csv_file in list(exp_path.glob('**/*metrics.csv')) + list(
        exp_path.glob('**/*.csv')
    ):
        df = parse_csv_metrics(csv_file)
        if not df.empty and 'train_loss' in df.columns:
            print(f'[+] Loaded CSV metrics: {csv_file}')
            return df

    for txt_file in (
        list(exp_path.glob('**/*.log'))
        + list(exp_path.glob('**/*.out'))
        + list(exp_path.glob('**/*.txt'))
    ):
        df = parse_text_log(txt_file)
        if not df.empty:
            print(f'[+] Loaded text log: {txt_file}')
            return df

    print(f"[!] Warning: No valid log metrics found in '{exp_dir}'")
    return pd.DataFrame()


def plot_individual_dashboard(
    exp_name: str,
    df: pd.DataFrame,
    output_path: str,
    color: str = '#1f77b4',
    smooth_weight: float = 0.85,
):
    """Generates a 4-panel individual dashboard for a single training run."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), dpi=300, layout='constrained')

    # Panel 1: Training Loss
    if 'train_loss' in df.columns:
        axes[0].plot(df['step'], df['train_loss'], alpha=0.25, color=color)
        smoothed = df['train_loss'].ewm(alpha=1 - smooth_weight).mean()
        axes[0].plot(
            df['step'], smoothed, color=color, linewidth=2.0, label='Training Loss'
        )
        axes[0].set_title('Loss Trajectory', fontweight='bold')
        axes[0].set_xlabel('Step')
        axes[0].set_ylabel('Loss (Cross-Entropy)')
        axes[0].grid(True, linestyle='--', alpha=0.5)
        axes[0].legend()

    # Panel 2: Throughput / Speed
    if 'global_processed_positions_per_sec' in df.columns:
        axes[1].plot(
            df['step'],
            df['global_processed_positions_per_sec'],
            color='#2ca02c',
            linewidth=2.0,
            label='Speed (pos/s)',
        )
        axes[1].set_title('Processing Speed', fontweight='bold')
        axes[1].set_xlabel('Step')
        axes[1].set_ylabel('Processed Positions / Sec')
        axes[1].grid(True, linestyle='--', alpha=0.5)
        axes[1].legend()
    else:
        axes[1].text(
            0.5,
            0.5,
            'No Speed Data Logged',
            ha='center',
            va='center',
            transform=axes[1].transAxes,
            color='gray',
        )
        axes[1].set_title('Throughput', fontweight='bold')

    # Panel 3: Gradient Norm
    if 'grad_norm' in df.columns and not df['grad_norm'].isna().all():
        axes[2].plot(df['step'], df['grad_norm'], alpha=0.25, color=color)
        smoothed_g = df['grad_norm'].ewm(alpha=1 - smooth_weight).mean()
        axes[2].plot(
            df['step'],
            smoothed_g,
            color=color,
            linewidth=2.0,
            label='Grad Norm',
        )
        axes[2].set_title('Gradient Stability', fontweight='bold')
        axes[2].set_xlabel('Step')
        axes[2].set_ylabel('Grad Norm')
        axes[2].grid(True, linestyle='--', alpha=0.5)
        axes[2].legend()
    else:
        axes[2].text(
            0.5,
            0.5,
            'Grad Norm N/A',
            ha='center',
            va='center',
            transform=axes[2].transAxes,
            color='gray',
        )
        axes[2].set_title('Gradient Stability', fontweight='bold')

    # Panel 4: Same-Position Rate (%)
    if (
        'step_same_position_rate_pct' in df.columns
        and not df['step_same_position_rate_pct'].isna().all()
    ):
        axes[3].plot(df['step'], df['step_same_position_rate_pct'], alpha=0.25, color='#d62728')
        smoothed_s = df['step_same_position_rate_pct'].ewm(alpha=1 - smooth_weight).mean()
        axes[3].plot(
            df['step'],
            smoothed_s,
            color='#d62728',
            linewidth=2.0,
            label='Same-Pos Rate %',
        )
        axes[3].set_title('Same-Position Density', fontweight='bold')
        axes[3].set_xlabel('Step')
        axes[3].set_ylabel('Same-Position Rate (%)')
        axes[3].grid(True, linestyle='--', alpha=0.5)
        axes[3].legend()
    else:
        axes[3].text(
            0.5,
            0.5,
            'Baseline (0% Freezing)',
            ha='center',
            va='center',
            transform=axes[3].transAxes,
            color='gray',
        )
        axes[3].set_title('Same-Position Density', fontweight='bold')

    plt.suptitle(
        f'Individual Pre-Training Metrics: {exp_name}',
        fontweight='bold',
    )
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f'[✓] Individual dashboard saved to: {output_path}')


def plot_comparison_dashboard(
    experiments: dict,
    output_path: str = 'fig3_training_metrics.png',
    smooth_weight: float = 0.85,
):
    """Generates a side-by-side comparative dashboard with Loss Delta."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=300, layout='constrained')
    colors = {'Baseline (Standard RoPE)': '#1f77b4', 'Proposed (SDPE)': '#d62728'}

    dfs = {}
    for name, folder in experiments.items():
        df = load_experiment_data(folder)
        if not df.empty:
            dfs[name] = df

    if not dfs:
        print('[!] Error: No metrics data available for comparison.')
        return

    # Panel 1: Training Loss Comparison
    for name, df in dfs.items():
        c = colors.get(name, '#2ca02c')
        axes[0].plot(df['step'], df['train_loss'], alpha=0.2, color=c)
        smoothed = df['train_loss'].ewm(alpha=1 - smooth_weight).mean()
        axes[0].plot(df['step'], smoothed, label=name, color=c, linewidth=2.0)

    axes[0].set_title('Training Loss Comparison', fontweight='bold')
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('Loss (Cross-Entropy)')
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend()

    # Panel 2: Loss Advantage (Baseline - SDPE)
    keys = list(dfs.keys())
    if len(keys) >= 2:
        base_name, sdpe_name = keys[0], keys[1]
        merged = pd.merge(
            dfs[base_name], dfs[sdpe_name], on='step', suffixes=('_base', '_sdpe')
        )
        merged['loss_delta'] = merged['train_loss_base'] - merged['train_loss_sdpe']

        axes[1].axhline(0, color='black', linestyle='--', alpha=0.7)
        axes[1].plot(
            merged['step'], merged['loss_delta'], alpha=0.25, color='#2ca02c'
        )
        axes[1].plot(
            merged['step'],
            merged['loss_delta'].ewm(alpha=1 - smooth_weight).mean(),
            color='#2ca02c',
            linewidth=2.0,
            label='Loss Delta (Baseline - SDPE)',
        )
        axes[1].set_title(
            'Loss Advantage (Positive = SDPE Outperforms)', fontweight='bold'
        )
        axes[1].set_xlabel('Step')
        axes[1].set_ylabel('Loss Difference')
        axes[1].grid(True, linestyle='--', alpha=0.5)
        axes[1].legend()

    # Panel 3: Gradient Norm Stability
    for name, df in dfs.items():
        c = colors.get(name, '#2ca02c')
        if 'grad_norm' in df.columns and not df['grad_norm'].isna().all():
            axes[2].plot(df['step'], df['grad_norm'], alpha=0.2, color=c)
            smoothed_g = df['grad_norm'].ewm(alpha=1 - smooth_weight).mean()
            axes[2].plot(
                df['step'],
                smoothed_g,
                label=name,
                color=c,
                linewidth=2.0,
            )

    axes[2].set_title('Gradient Norm Stability', fontweight='bold')
    axes[2].set_xlabel('Step')
    axes[2].set_ylabel('Grad Norm')
    axes[2].grid(True, linestyle='--', alpha=0.5)
    axes[2].legend()

    plt.suptitle(
        'LitGPT Pre-Training: Baseline RoPE vs SDPE Comparative Dashboard',
        fontweight='bold',
        fontsize=13,
    )
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f'[✓] Comparison dashboard saved to: {output_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Plot LitGPT Training Loss, Throughput, and Gradient Norms.'
    )
    parser.add_argument('--baseline', type=str, default='out/baseline_run')
    parser.add_argument('--sdpe', type=str, default='out/sdpe_run')
    parser.add_argument(
        '--mode',
        type=str,
        choices=['individual', 'compare', 'all'],
        default='all',
    )
    parser.add_argument(
        '--output', type=str, default='fig3_training_metrics.png'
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

    if args.mode in ['individual', 'all']:
        for name, path in exp_map.items():
            df_exp = load_experiment_data(path)
            if not df_exp.empty:
                out_name = os.path.join(path, f"{name.split()[0].lower()}_metrics.png")
                c = '#1f77b4' if 'Baseline' in name else '#d62728'
                plot_individual_dashboard(
                    name, df_exp, out_name, color=c, smooth_weight=args.smooth
                )

    if args.mode in ['compare', 'all']:
        plot_comparison_dashboard(
            exp_map, output_path=args.output, smooth_weight=args.smooth
        )