#!/bin/bash
# Usage: ./preserve_results.sh <RUN_LABEL> [MODEL_NAME] [BLOCK_SIZE] [MAX_STEPS]

LABEL=${1:-"run_$(date +%Y%m%d_%H%M%S)"}
MODEL_NAME=${2:-"pythia-160m"}
BLOCK_SIZE=${3:-"512"}
MAX_STEPS=${4:-"4577637"}

ARCHIVE_DIR="archives/${LABEL}"
REGISTRY_FILE="archives/archive_registry.csv"
TIMESTAMP=$(date -u +"%Y-%m-%d %H:%M:%S UTC")

echo "=== Moving and Archiving Results to: ${ARCHIVE_DIR} ==="
mkdir -p "${ARCHIVE_DIR}/out"
mkdir -p "${ARCHIVE_DIR}/images"
mkdir -p "${ARCHIVE_DIR}/csv"
mkdir -p "${ARCHIVE_DIR}/logs"

# 1. Extract final loss values prior to file operations
BASE_LOSS="N/A"
SDPE_LOSS="N/A"
if [ -f "out/baseline_run/metrics.csv" ]; then
    BASE_LOSS=$(tail -n 1 out/baseline_run/metrics.csv | cut -d',' -f2)
fi
if [ -f "out/sdpe_run/metrics.csv" ]; then
    SDPE_LOSS=$(tail -n 1 out/sdpe_run/metrics.csv | cut -d',' -f2)
fi

# 2. Move out/ directory contents intact (Run ONLY after training is fully completed)
if [ -d "out" ]; then
    mv out/* "${ARCHIVE_DIR}/out/" 2>/dev/null
    echo "[✓] Moved out/ checkpoints and metrics CSVs"
fi

# 3. Move all generated image plots (.png)
mv *.png "${ARCHIVE_DIR}/images/" 2>/dev/null && echo "[✓] Moved image files (.png) to images/"

# 4. Move all root CSV result tables (.csv)
mv *.csv "${ARCHIVE_DIR}/csv/" 2>/dev/null && echo "[✓] Moved CSV result files to csv/"

# 5. Move Slurm stdout/stderr logs from logs/ directory
mv logs/*.out "${ARCHIVE_DIR}/logs/" 2>/dev/null || true
mv logs/*.err "${ARCHIVE_DIR}/logs/" 2>/dev/null || true
mv logs/*.log "${ARCHIVE_DIR}/logs/" 2>/dev/null || true
echo "[✓] Moved Slurm stdout/stderr logs to logs/"

# 6. Generate manifest.json inside archive
cat <<EOF > "${ARCHIVE_DIR}/manifest.json"
{
  "archive_label": "${LABEL}",
  "timestamp": "${TIMESTAMP}",
  "slurm_job_id": "${SLURM_JOB_ID:-'local'}",
  "model_name": "${MODEL_NAME}",
  "context_length": ${BLOCK_SIZE},
  "max_steps": ${MAX_STEPS},
  "baseline_final_loss": "${BASE_LOSS}",
  "sdpe_final_loss": "${SDPE_LOSS}"
}
EOF

# 7. Append entry to master CSV registry
if [ ! -f "${REGISTRY_FILE}" ]; then
    echo "timestamp,archive_label,slurm_job_id,model_name,context_length,max_steps,baseline_loss,sdpe_loss" > "${REGISTRY_FILE}"
fi
echo "${TIMESTAMP},${LABEL},${SLURM_JOB_ID:-'local'},${MODEL_NAME},${BLOCK_SIZE},${MAX_STEPS},${BASE_LOSS},${SDPE_LOSS}" >> "${REGISTRY_FILE}"

echo "[✓] Manifest generated: ${ARCHIVE_DIR}/manifest.json"
echo "[✓] Master registry updated: ${REGISTRY_FILE}"
echo "=== ARCHIVING & MOVING COMPLETE FOR: ${LABEL} ==="