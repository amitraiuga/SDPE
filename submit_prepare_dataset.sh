#!/usr/bin/env bash
#SBATCH --job-name=Prep_10B_Dataset
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/prep_dataset_%j.out
#SBATCH --error=logs/prep_dataset_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ak91155@uga.edu

set -Eeuo pipefail

module load Python/3.11.3-GCCcore-12.3.0

cd "$SLURM_SUBMIT_DIR"

if [[ ! -f "sdpe_env/bin/activate" ]]; then
    echo "[ERROR] Virtual environment not found." >&2
    exit 1
fi

if [[ ! -f "prepare_dataset.py" ]]; then
    echo "[ERROR] Missing prepare_dataset.py." >&2
    exit 1
fi

# Fail-closed checks for existing outputs
if [[ -e "data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt" ]] || \
   [[ -e "data/fineweb_edu_10B/ctx512/dataset_manifest_ctx512.json" ]]; then
    echo "[ERROR] Context-512 outputs already exist." >&2
    exit 1
fi

if [[ -e "data/fineweb_edu_10B/ctx1024/train_tokens_ctx1024.pt" ]] || \
   [[ -e "data/fineweb_edu_10B/ctx1024/dataset_manifest_ctx1024.json" ]]; then
    echo "[ERROR] Context-1024 outputs already exist." >&2
    exit 1
fi

source sdpe_env/bin/activate

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

readonly TOKENIZER_NAME="openai-community/gpt2"
readonly LOCKED_TOKENIZER_REV="11c5a3d5811f50298f278a704980280950aedb10"
readonly LOCKED_DATASET_REV="main"

python --version
python -m py_compile prepare_dataset.py
mkdir -p data logs
df -h data

echo "=== Verifying remote Hugging Face revisions ==="
verify_hf_revision() {
    local repo_id="$1"
    local repo_type="$2"
    local revision="$3"

    python - "$repo_id" "$repo_type" "$revision" <<'PY'
import sys
from huggingface_hub import HfApi

repo_id, repo_type, revision = sys.argv[1:4]
api = HfApi()

if repo_type == "model":
    info = api.model_info(repo_id=repo_id, revision=revision)
elif repo_type == "dataset":
    info = api.dataset_info(repo_id=repo_id, revision=revision)
else:
    raise ValueError(f"Unsupported repository type: {repo_type}")

print(f"[OK] Verified {repo_id} (Revision/Branch: {revision})", flush=True)
PY
}

verify_hf_revision "$TOKENIZER_NAME" "model" "$LOCKED_TOKENIZER_REV"
verify_hf_revision "HuggingFaceFW/fineweb-edu" "dataset" "$LOCKED_DATASET_REV"

echo "=== Preparing context-512 packed token artifact ==="
python prepare_dataset.py \
    --out_path data/fineweb_edu_10B/ctx512/train_tokens_ctx512.pt \
    --manifest_out data/fineweb_edu_10B/ctx512/dataset_manifest_ctx512.json \
    --block_size 512 \
    --max_tokens 10000000000 \
    --tokenizer_name "$TOKENIZER_NAME" \
    --tokenizer_revision "$LOCKED_TOKENIZER_REV" \
    --dataset_revision "$LOCKED_DATASET_REV"

echo "=== Preparing context-1024 packed token artifact ==="
python prepare_dataset.py \
    --out_path data/fineweb_edu_10B/ctx1024/train_tokens_ctx1024.pt \
    --manifest_out data/fineweb_edu_10B/ctx1024/dataset_manifest_ctx1024.json \
    --block_size 1024 \
    --max_tokens 10000000000 \
    --tokenizer_name "$TOKENIZER_NAME" \
    --tokenizer_revision "$LOCKED_TOKENIZER_REV" \
    --dataset_revision "$LOCKED_DATASET_REV"

echo "=== Dataset preparation completed successfully ==="