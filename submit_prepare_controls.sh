#!/usr/bin/env bash
#SBATCH --job-name=Prep_Controls
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/prep_controls_%j.out
#SBATCH --error=logs/prep_controls_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=ak91155@uga.edu

set -Eeuo pipefail

module load Python/3.11.3-GCCcore-12.3.0
cd "$SLURM_SUBMIT_DIR"

if [[ ! -f "sdpe_env/bin/activate" ]]; then
    echo "[ERROR] Virtual environment not found." >&2
    exit 1
fi

if [[ ! -f "prepare_control_positions.py" ]]; then
    echo "[ERROR] Missing prepare_control_positions.py." >&2
    exit 1
fi

# Verify required control dictionaries exist before generating positions
for dict_file in \
    "configs/dictionaries/structural_token_ids.pt" \
    "configs/dictionaries/s_freq_random.pt" \
    "configs/dictionaries/s_occ_random.pt"
do
    if [[ ! -f "$dict_file" ]]; then
        echo "[ERROR] Required control dictionary missing: $dict_file. Run preprocess_dictionaries.py first." >&2
        exit 1
    fi
done

source sdpe_env/bin/activate

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

python --version
python -m py_compile prepare_control_positions.py

# Fail-closed storage preflight (ensure at least 750 GB available)
mkdir -p data logs
df -h data

available_kb=$(df -Pk data | awk 'NR==2 {print $4}')
required_kb=$((750 * 1024 * 1024)) # 750 GB in KB

if (( available_kb < required_kb )); then
    echo "[ERROR] Insufficient disk space on data partition. Available: $((available_kb / 1024 / 1024)) GB, Required: 750 GB." >&2
    exit 1
fi

# Comprehensive preflight: validate inputs, manifests, existing outputs, and stale temporaries
CONTEXTS=(512 1024)
MODES=("sdpe_full" "uniform" "freq_random" "occ_random")

for ctx in "${CONTEXTS[@]}"; do
    tokens_path="data/fineweb_edu_10B/ctx${ctx}/train_tokens_ctx${ctx}.pt"
    dataset_manifest="data/fineweb_edu_10B/ctx${ctx}/dataset_manifest_ctx${ctx}.json"

    if [[ ! -f "$tokens_path" ]]; then
        echo "[ERROR] Missing token artifact: $tokens_path" >&2
        exit 1
    fi

    if [[ ! -f "$dataset_manifest" ]]; then
        echo "[ERROR] Missing dataset manifest: $dataset_manifest" >&2
        exit 1
    fi

    for mode in "${MODES[@]}"; do
        out_path="data/fineweb_edu_10B/ctx${ctx}/train_${mode}_pos_ctx${ctx}.bin"
        manifest_out="data/fineweb_edu_10B/ctx${ctx}/pos_manifest_${mode}_ctx${ctx}.json"

        if [[ -e "$out_path" ]] || [[ -e "$manifest_out" ]]; then
            echo "[ERROR] Output already exists for mode=${mode}, context=${ctx}: $out_path" >&2
            exit 1
        fi

        if [[ -e "${out_path}.tmp" ]] || [[ -e "${manifest_out}.tmp" ]]; then
            echo "[ERROR] Stale temporary output exists for mode=${mode}, context=${ctx}" >&2
            exit 1
        fi
    done
done

echo "=== Starting Control Position Generation ==="

for ctx in "${CONTEXTS[@]}"; do
    tokens_path="data/fineweb_edu_10B/ctx${ctx}/train_tokens_ctx${ctx}.pt"

    for mode in "${MODES[@]}"; do
        out_path="data/fineweb_edu_10B/ctx${ctx}/train_${mode}_pos_ctx${ctx}.bin"
        manifest_out="data/fineweb_edu_10B/ctx${ctx}/pos_manifest_${mode}_ctx${ctx}.json"

        echo "[INFO] Generating position artifact: mode=${mode}, context=${ctx}"
        python prepare_control_positions.py \
            --tokens_path "$tokens_path" \
            --out_path "$out_path" \
            --manifest_out "$manifest_out" \
            --position_mode "$mode" \
            --block_size "$ctx"
    done
done

echo "=== Control Positions Completed Successfully ==="