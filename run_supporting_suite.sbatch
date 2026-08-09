#!/usr/bin/env bash
#SBATCH --job-name=SDPE_20Run_Suite
#SBATCH --partition=gpu_p
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:H100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --array=1-20%4
#SBATCH --output=logs/suite_%A_%a.out
#SBATCH --error=logs/suite_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ak91155@uga.edu

set -euo pipefail

# ==============================================================================
# Production Slurm Array Script for Locked 13 + 2 + 5 Suite
# ==============================================================================

module load CUDA/12.1.1
module load Python/3.11.3-GCCcore-12.3.0

cd "${SLURM_SUBMIT_DIR}"
source sdpe_env/bin/activate

# Add local LitGPT source to PYTHONPATH
export PYTHONPATH="$SLURM_SUBMIT_DIR/litgpt:${PYTHONPATH:-}"

mkdir -p out/supporting_suite
mkdir -p logs

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    echo "ERROR: CUDA_VISIBLE_DEVICES is empty." >&2
    exit 1
fi

GPU_COUNT="$(awk -F',' '{print NF}' <<< "${CUDA_VISIBLE_DEVICES}")"

if [ "${GPU_COUNT}" -ne 4 ]; then
    echo "ERROR: Expected 4 visible GPUs, found ${GPU_COUNT}: ${CUDA_VISIBLE_DEVICES}" >&2
    exit 1
fi

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID is not defined." >&2
    exit 1
fi

echo "=================================================================="
echo "[INFO] Supporting Suite Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "[INFO] Array Job ID: ${SLURM_ARRAY_JOB_ID}"
echo "[INFO] Job ID: ${SLURM_JOB_ID}"
echo "[INFO] Node: $(hostname)"
echo "[INFO] CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "[INFO] Timestamp: $(date --iso-8601=seconds)"
echo "=================================================================="

set +e
python task_dispatcher.py "${SLURM_ARRAY_TASK_ID}"
EXIT_CODE=$?
set -e

echo "=================================================================="
echo "[INFO] Task ID ${SLURM_ARRAY_TASK_ID} finished with exit code ${EXIT_CODE}"
echo "[INFO] Timestamp: $(date --iso-8601=seconds)"
echo "=================================================================="

exit "${EXIT_CODE}"