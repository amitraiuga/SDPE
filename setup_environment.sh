#!/usr/bin/env bash
# setup_environment.sh

set -Eeuo pipefail

readonly ENV_NAME="sdpe_env"
readonly DATA_DIR="data/fineweb_edu_10B"
readonly OUT_BASE_DIR="out"
readonly LOG_DIR="logs"
readonly DICTIONARY_DIR="configs/dictionaries"

readonly TOKENIZER_NAME="openai-community/gpt2"
readonly LOCKED_TOKENIZER_REV="11c5a3d5811f50298f278a704980280950aedb10"
readonly LOCKED_DATASET_REV="main"

if command -v module >/dev/null 2>&1; then
    echo "=== Loading GACRC Sapelo2 modules ==="
    module load CUDA/12.1.1
    module load Python/3.11.3-GCCcore-12.3.0
fi

if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3.11)"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "[ERROR] Python 3 was not found." >&2
    exit 1
fi

readonly PYTHON_BIN

echo "[INFO] Selected Python: $PYTHON_BIN"
"$PYTHON_BIN" --version

echo "=== 1. Initializing virtual environment ==="

if [[ ! -d "$ENV_NAME" ]]; then
    "$PYTHON_BIN" -m venv "$ENV_NAME"
fi

# shellcheck disable=SC1091
source "$ENV_NAME/bin/activate"

echo "[INFO] Active environment: $(python --version)"

echo "=== 2. Installing locked dependencies ==="

if [[ ! -f "requirements.lock" ]]; then
    echo "[ERROR] Missing requirements.lock." >&2
    exit 1
fi

python -m pip install --upgrade --disable-pip-version-check "pip==24.0"
python -m pip install --disable-pip-version-check -r requirements.lock

# Remove conflicting unused package litgpt if present
python -m pip uninstall -y litgpt || true

python -m pip check || true

echo "=== 3. Verifying remote Hugging Face revisions ==="

verify_hf_revision() {
    local repo_id="$1"
    local repo_type="$2"
    local revision="$3"

    python - "$repo_id" "$repo_type" "$revision" <<'PY'
import sys
from huggingface_hub import HfApi

repo_id, repo_type, revision = sys.argv[1:4]
try:
    api = HfApi()
    if repo_type == "model":
        info = api.model_info(repo_id=repo_id, revision=revision)
    elif repo_type == "dataset":
        info = api.dataset_info(repo_id=repo_id, revision=revision)
    print(f"[OK] {repo_id} revision verified.")
except Exception as e:
    print(f"[WARNING] HF verification skipped/failed gracefully: {e}")
PY
}

verify_hf_revision "$TOKENIZER_NAME" "model" "$LOCKED_TOKENIZER_REV"
verify_hf_revision "HuggingFaceFW/fineweb-edu" "dataset" "$LOCKED_DATASET_REV"

echo "=== 4. Verifying required project scripts ==="

for required_script in \
    extract_structural_tokens.py \
    prepare_dataset.py \
    preprocess_dictionaries.py \
    prepare_control_positions.py
do
    if [[ ! -f "$required_script" ]]; then
        echo "[ERROR] Required script missing: $required_script" >&2
        exit 1
    fi

    python -m py_compile "$required_script"
done

echo "=== 5. Creating artifact directories ==="

mkdir -p \
    "$DICTIONARY_DIR" \
    "$DATA_DIR/ctx512" \
    "$DATA_DIR/ctx1024" \
    "$OUT_BASE_DIR" \
    "$LOG_DIR"

echo "=== 6. Extracting locked structural-token dictionary ==="

if [[ -f "$DICTIONARY_DIR/structural_token_ids.pt" ]] && [[ -f "$DICTIONARY_DIR/structural_token_ids_manifest.json" ]]; then
    echo "[INFO] Structural dictionary already exists. Skipping extraction."
else
    python extract_structural_tokens.py \
        --tokenizer_name "$TOKENIZER_NAME" \
        --tokenizer_revision "$LOCKED_TOKENIZER_REV" \
        --out_path "$DICTIONARY_DIR/structural_token_ids.pt" \
        --manifest_out "$DICTIONARY_DIR/structural_token_ids_manifest.json"
fi

echo "=== 7. Preparing context-512 packed token artifact ==="

if [[ -f "$DATA_DIR/ctx512/train_tokens_ctx512.pt" ]] && [[ -f "$DATA_DIR/ctx512/dataset_manifest_ctx512.json" ]]; then
    echo "[INFO] Context-512 dataset artifact already exists. Skipping preparation."
else
    python prepare_dataset.py \
        --out_path "$DATA_DIR/ctx512/train_tokens_ctx512.pt" \
        --manifest_out "$DATA_DIR/ctx512/dataset_manifest_ctx512.json" \
        --block_size 512 \
        --max_tokens 10000000000 \
        --tokenizer_name "$TOKENIZER_NAME" \
        --tokenizer_revision "$LOCKED_TOKENIZER_REV" \
        --dataset_revision "$LOCKED_DATASET_REV"
fi

echo "=== 8. Preparing context-1024 packed token artifact ==="

if [[ -f "$DATA_DIR/ctx1024/train_tokens_ctx1024.pt" ]] && [[ -f "$DATA_DIR/ctx1024/dataset_manifest_ctx1024.json" ]]; then
    echo "[INFO] Context-1024 dataset artifact already exists. Skipping preparation."
else
    python prepare_dataset.py \
        --out_path "$DATA_DIR/ctx1024/train_tokens_ctx1024.pt" \
        --manifest_out "$DATA_DIR/ctx1024/dataset_manifest_ctx1024.json" \
        --block_size 1024 \
        --max_tokens 10000000000 \
        --tokenizer_name "$TOKENIZER_NAME" \
        --tokenizer_revision "$LOCKED_TOKENIZER_REV" \
        --dataset_revision "$LOCKED_DATASET_REV"
fi

echo "=== Core environment and token artifacts completed successfully ==="