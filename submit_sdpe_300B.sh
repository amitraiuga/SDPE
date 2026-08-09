#!/usr/bin/env bash
#SBATCH --job-name=SDPE_300B
#SBATCH --partition=gpu_p
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:H100:4
#SBATCH --mem=250G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/sdpe_300b_%j.out
#SBATCH --error=logs/sdpe_300b_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ak91155@uga.edu

set -Eeuo pipefail

module load CUDA/12.1.1
module load Python/3.11.3-GCCcore-12.3.0

cd "$SLURM_SUBMIT_DIR"

if [[ ! -f "sdpe_env/bin/activate" ]]; then
    echo "[ERROR] Virtual environment not found." >&2
    exit 1
fi

if [[ ! -f "train_sdpe_ddp_resumable.py" ]]; then
    echo "[ERROR] Missing train_sdpe_ddp_resumable.py." >&2
    exit 1
fi

if [[ ! -f "data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt" ]]; then
    echo "[ERROR] Missing context-512 token artifact." >&2
    exit 1
fi

if [[ ! -f "data/fineweb_edu_10B/ctx512/train_sdpe_full_pos_ctx512.bin" ]]; then
    echo "[ERROR] Missing context-512 SDPE position artifact." >&2
    exit 1
fi

source sdpe_env/bin/activate

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$SLURM_SUBMIT_DIR/litgpt:${PYTHONPATH:-}"

echo "=================================================="
echo "EXECUTION NODE AND HARDWARE TELEMETRY"
echo "=================================================="
echo "Slurm Job ID         : $SLURM_JOB_ID"
echo "Slurm Job Name       : $SLURM_JOB_NAME"
echo "Allocated Node       : $SLURM_NODELIST"
echo "CUDA Visible Devices : $CUDA_VISIBLE_DEVICES"
echo "Host Name            : $(hostname)"
echo "GPU Hardware Info    :"
nvidia-smi \
    --query-gpu=name,driver_version,memory.total \
    --format=csv,noheader
echo "=================================================="

python -m py_compile train_sdpe_ddp_resumable.py

torchrun \
    --nproc_per_node=4 \
    train_sdpe_ddp_resumable.py \
    --data_path data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt \
    --sdpe_pos_path data/fineweb_edu_10B/ctx512/train_sdpe_full_pos_ctx512.bin \
    --anchor_token_id 50256 \
    --position_mode sdpe_full \
    --run_id sdpe_300b_run1 \
    --out_dir out/sdpe_run \
    --model_name pythia-160m \
    --block_size 512 \
    --max_steps 4577637 \
    --batch_size 16 \
    --grad_accum 2 \
    --lr 6e-4 \
    --rolling_freq 5000 \
    --milestone_freq 100000 \
    --max_hours 167.0