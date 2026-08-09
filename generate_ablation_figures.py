#!/usr/bin/env python3
"""
generate_ablation_figures.py
Scans structured supporting suite outputs and generates publication-ready 
ablation suite figures with numerical sorting and explicit run_01 baseline selection.
"""

import os
import glob
import re
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def extract_task_number(dirname):
    """Extracts task or run number for numerical sorting to prevent lexicographic errors."""
    match = re.search(r'(?:run|task)_?(\d+)', dirname, re.IGNORECASE)
    if match:
        return int(match.group(1))
    numbers = re.findall(r'\d+', dirname)
    return int(numbers[0]) if numbers else 999

def generate_figures():
    output_dir = "out/figures/ablation_run"
    os.makedirs(output_dir, exist_ok=True)
    
    raw_run_dirs = glob.glob("out/supporting_suite/*")
    if not raw_run_dirs:
        print(f"[!] Warning: No supporting suite directories found under out/supporting_suite/")
        return

    # Sort numerically using extracted task/run numbers
    run_dirs = sorted(raw_run_dirs, key=lambda x: extract_task_number(os.path.basename(x)))
    
    results = []
    for run_dir in run_dirs:
        if not os.path.isdir(run_dir):
            continue
            
        folder_name = os.path.basename(run_dir)
        metrics_csv = os.path.join(run_dir, "metrics.csv")
        
        final_loss = np.nan
        avg_speed = 0.0
        
        if os.path.isfile(metrics_csv):
            try:
                df_metrics = pd.read_csv(metrics_csv)
                if not df_metrics.empty:
                    df_metrics = df_metrics.sort_values("step")
                    if "train_loss" in df_metrics.columns:
                        final_loss = float(df_metrics["train_loss"].iloc[-1])
                    if "global_processed_positions_per_sec" in df_metrics.columns:
                        avg_speed = float(df_metrics["global_processed_positions_per_sec"].mean())
            except Exception as e:
                print(f"[!] Error parsing {metrics_csv}: {e}")

        results.append({
            "Run": folder_name,
            "Loss": final_loss,
            "Speed": avg_speed
        })

    df = pd.DataFrame(results)
    if df.empty or df["Loss"].isna().all():
        print("[!] Error: No valid loss data extracted from metrics CSVs.")
        return

    df["TaskLabel"] = [f"Task {i+1:02d}" for i in range(len(df))]

    # Set publication style formatting
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 300
    })

    # Explicitly select baseline as run_01 or task_01
    baseline_loss = df["Loss"].iloc[0]
    for idx, row in df.iterrows():
        if "run_01" in row["Run"].lower() or "task_01" in row["Run"].lower():
            baseline_loss = row["Loss"]
            break

    colors = ['#1f77b4' if loss >= baseline_loss else '#d62728' for loss in df["Loss"]]

    # ---------------------------------------------------------
    # 1. Standalone Figure: Loss Convergence
    # ---------------------------------------------------------
    fig_loss, ax_loss = plt.subplots(figsize=(9, 5))
    ax_loss.bar(df["TaskLabel"], df["Loss"], color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)
    ax_loss.axhline(y=baseline_loss, color='red', linestyle='--', linewidth=1, label='Baseline Control Reference (run_01)')
    ax_loss.set_ylabel("Final Training Loss")
    ax_loss.set_title("Loss Convergence Across 20-Task Ablation Suite")
    ax_loss.tick_params(axis='x', rotation=90)
    ax_loss.legend(loc='upper right', frameon=True)
    ax_loss.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    loss_path = os.path.join(output_dir, "loss_convergence.pdf")
    plt.savefig(loss_path, format="pdf", bbox_inches="tight")
    plt.close(fig_loss)

    # ---------------------------------------------------------
    # 2. Standalone Figure: Throughput Stability
    # ---------------------------------------------------------
    fig_speed, ax_speed = plt.subplots(figsize=(9, 5))
    ax_speed.plot(df["TaskLabel"], df["Speed"], marker='o', color='#2ca02c', linestyle='-', linewidth=1.5, markersize=4)
    ax_speed.set_ylabel("Throughput (positions/sec)")
    ax_speed.set_title("Computational Throughput Stability")
    ax_speed.tick_params(axis='x', rotation=90)
    ax_speed.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    speed_path = os.path.join(output_dir, "throughput_stability.pdf")
    plt.savefig(speed_path, format="pdf", bbox_inches="tight")
    plt.close(fig_speed)

    # ---------------------------------------------------------
    # 3. Combined Figure (Side-by-Side)
    # ---------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss Axis
    ax1.bar(df["TaskLabel"], df["Loss"], color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)
    ax1.axhline(y=baseline_loss, color='red', linestyle='--', linewidth=1, label='Baseline Control (run_01)')
    ax1.set_ylabel("Final Training Loss")
    ax1.set_title("(a) Loss Convergence")
    ax1.tick_params(axis='x', rotation=90)
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(axis='y', linestyle=':', alpha=0.6)

    # Speed Axis
    ax2.plot(df["TaskLabel"], df["Speed"], marker='o', color='#2ca02c', linestyle='-', linewidth=1.5, markersize=4)
    ax2.set_ylabel("Throughput (positions/sec)")
    ax2.set_title("(b) Throughput Stability")
    ax2.tick_params(axis='x', rotation=90)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    combined_path = os.path.join(output_dir, "combined_ablation_metrics.pdf")
    plt.savefig(combined_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"[INFO] Successfully generated clean figures in: {output_dir}/")
    print(f"       -> loss_convergence.pdf")
    print(f"       -> throughput_stability.pdf")
    print(f"       -> combined_ablation_metrics.pdf")

if __name__ == "__main__":
    generate_figures()