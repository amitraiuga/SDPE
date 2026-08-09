#!/bin/bash
#SBATCH --job-name=Post_Process_300B
#SBATCH --partition=gpu_p
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=post_process_%j.out
#SBATCH --error=post_process_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ak91155@uga.edu

set -Eeuo pipefail

module load CUDA/12.1.1 Python/3.11.3-GCCcore-12.3.0
cd "$SLURM_SUBMIT_DIR"
source sdpe_env/bin/activate

export PYTHONUNBUFFERED=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/litgpt:${PYTHONPATH:-}"

echo "=================================================="
echo "AUTOMATED POST-RUN EVALUATION & ARCHIVING"
echo "=================================================="
echo "Slurm Job ID   : $SLURM_JOB_ID"
echo "Execution Node : $SLURM_NODELIST"
echo "Host Name      : $(hostname)"
echo "=================================================="

# Single Source of Truth Settings
MODEL_NAME="pythia-160m"
BLOCK_SIZE=512
RUN_LABEL="pythia160m_300B"

# 1. Generate All Figures, Loss Plots, Speed Dashboards & NIAH Heatmaps
python generate_results.py \
    --model_name "$MODEL_NAME" \
    --block_size "$BLOCK_SIZE" \
    --baseline_dir out/baseline_run \
    --sdpe_dir out/sdpe_run

# 2. Reorganize & Archive Artifacts
if [ -f "./preserve_results.sh" ]; then
    chmod +x preserve_results.sh
    ./preserve_results.sh "$RUN_LABEL" "$MODEL_NAME" "$BLOCK_SIZE" 4577637
fi

echo "=================================================="
echo "[✓] POST-RUN PIPELINE COMPLETED AND ARCHIVED SUCCESSFULLY"
echo "=================================================="