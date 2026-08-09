#!/usr/bin/env bash
# launch_300B_pipeline.sh

set -Eeuo pipefail

mkdir -p logs

for script in \
    submit_baseline_300B.sh \
    submit_sdpe_300B.sh \
    submit_post_process.sh
do
    if [[ ! -f "$script" ]]; then
        echo "[ERROR] Missing submission script: $script" >&2
        exit 1
    fi
done

chmod +x \
    submit_baseline_300B.sh \
    submit_sdpe_300B.sh \
    submit_post_process.sh

echo "=================================================="
echo "LAUNCHING AUTOMATED 300B TOKEN RESUMABLE PIPELINE"
echo "=================================================="

# Baseline chain: 3 x 7-day allocations (using afterany to allow resumable timeout continuations)
BASE_JOB1=$(sbatch --parsable submit_baseline_300B.sh)
BASE_JOB1=${BASE_JOB1%%;*}
echo "[+] Submitted Baseline Job 1: $BASE_JOB1"

BASE_JOB2=$(sbatch \
    --parsable \
    --dependency="afterany:$BASE_JOB1" \
    submit_baseline_300B.sh)
BASE_JOB2=${BASE_JOB2%%;*}
echo "[+] Submitted Baseline Job 2 after $BASE_JOB1: $BASE_JOB2"

BASE_JOB3=$(sbatch \
    --parsable \
    --dependency="afterany:$BASE_JOB2" \
    submit_baseline_300B.sh)
BASE_JOB3=${BASE_JOB3%%;*}
echo "[+] Submitted Baseline Job 3 after $BASE_JOB2: $BASE_JOB3"

echo "--------------------------------------------------"

# SDPE chain: 3 x 7-day allocations (using afterany for resumable timeout chains)
SDPE_JOB1=$(sbatch --parsable submit_sdpe_300B.sh)
SDPE_JOB1=${SDPE_JOB1%%;*}
echo "[+] Submitted SDPE Job 1: $SDPE_JOB1"

SDPE_JOB2=$(sbatch \
    --parsable \
    --dependency="afterany:$SDPE_JOB1" \
    submit_sdpe_300B.sh)
SDPE_JOB2=${SDPE_JOB2%%;*}
echo "[+] Submitted SDPE Job 2 after $SDPE_JOB1: $SDPE_JOB2"

SDPE_JOB3=$(sbatch \
    --parsable \
    --dependency="afterany:$SDPE_JOB2" \
    submit_sdpe_300B.sh)
SDPE_JOB3=${SDPE_JOB3%%;*}
echo "[+] Submitted SDPE Job 3 after $SDPE_JOB2: $SDPE_JOB3"

echo "--------------------------------------------------"

# Post-processing starts only after both final training jobs complete successfully (afterok)
POST_JOB=$(sbatch \
    --parsable \
    --dependency="afterok:$BASE_JOB3:$SDPE_JOB3" \
    submit_post_process.sh)
POST_JOB=${POST_JOB%%;*}

echo "[+] Submitted Post-Processing Job: $POST_JOB"
echo "[+] Waiting for successful completion of Baseline Job $BASE_JOB3 and SDPE Job $SDPE_JOB3"

echo "=================================================="
echo "[✓] All 7 jobs queued successfully."
echo "    Processing target: at least 300 billion tokens per model."
echo "=================================================="