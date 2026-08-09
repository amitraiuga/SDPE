#!/usr/bin/env python3
"""
summarize_suite.py
Aggregates metrics across the 20-task supporting suite from structured run folders.
"""

import os
import glob
import pandas as pd

def summarize_suite():
    results = []
    
    # Search for all task output directories under out/supporting_suite/
    run_dirs = sorted(glob.glob("out/supporting_suite/*"))
    
    if not run_dirs:
        print("[!] No supporting suite output directories found under out/supporting_suite/")
        return

    for run_dir in run_dirs:
        if not os.path.isdir(run_dir):
            continue
            
        folder_name = os.path.basename(run_dir)
        metrics_csv = os.path.join(run_dir, "metrics.csv")
        
        final_loss = "N/A"
        avg_speed = "N/A"
        total_steps = 0
        
        if os.path.isfile(metrics_csv):
            try:
                df = pd.read_csv(metrics_csv)
                if not df.empty:
                    df = df.sort_values("step")
                    if "train_loss" in df.columns:
                        final_loss = f"{df['train_loss'].iloc[-1]:.4f}"
                    if "global_processed_positions_per_sec" in df.columns:
                        avg_speed = f"{df['global_processed_positions_per_sec'].mean():.1f} pos/s"
                    if "step" in df.columns:
                        total_steps = int(df["step"].max())
            except Exception:
                final_loss = "Parse Error"
        else:
            final_loss = "Running / No CSV"

        results.append({
            "Run Directory": folder_name,
            "Total Steps": total_steps,
            "Final Loss": final_loss,
            "Avg Speed": avg_speed
        })
        
    summary_df = pd.DataFrame(results)
    print("\n=== Supporting Suite Execution Summary ===")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    summarize_suite()