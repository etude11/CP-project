#!/bin/bash
# ==============================================================================
#  GPT-2 Surprisal + Entropy Pipeline — SLURM Batch Script
#  Self-contained: installs venv, downloads corpus + models, runs extraction.
#  Everything lives on $SCRATCH — /home2 is never written to.
#
#  Submit from project root:
#      sbatch scripts/hpc/run_surprisal.slurm
# ==============================================================================

#SBATCH --job-name=gpt2_surprisal
#SBATCH --nodelist=gnode075
#SBATCH --ntasks=1  
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/surprisal_%j.out
#SBATCH --error=logs/surprisal_%j.err

set -euo pipefail

# ==============================================================================
# 0.  Paths — everything on scratch, nothing in /home2
# ==============================================================================
PROJECT_DIR="${SLURM_SUBMIT_DIR}"
SCRATCH_BASE="/scratch/${USER}"
SCRATCH_DIR="${SCRATCH_BASE}/cp_project"
VENV_DIR="${SCRATCH_DIR}/venv"
CACHE_DIR="${SCRATCH_DIR}/cache"
LOG_DIR="${PROJECT_DIR}/logs"

mkdir -p "${VENV_DIR}" "${CACHE_DIR}" "${LOG_DIR}"

echo "============================================================"
echo " Job ID  : ${SLURM_JOB_ID}"
echo " Node    : $(hostname)"
echo " GPUs    : ${CUDA_VISIBLE_DEVICES:-all}"
echo " Scratch : ${SCRATCH_DIR}"
echo " Project : ${PROJECT_DIR}"
echo "============================================================"

# ==============================================================================
# 1.  Redirect ALL caches to scratch
# ==============================================================================
export HF_HOME="${CACHE_DIR}/huggingface"
export HF_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TORCH_HOME="${CACHE_DIR}/torch"
export PIP_CACHE_DIR="${CACHE_DIR}/pip"
export TMPDIR="${SCRATCH_DIR}/tmp"
mkdir -p "${TMPDIR}"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="false"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ==============================================================================
# 2.  Load cluster modules
# ==============================================================================
module purge 2>/dev/null || true
module load cuda/12.1   2>/dev/null || echo "[warn] cuda/12.1 not found — using system CUDA"
module load python/3.11 2>/dev/null || echo "[warn] python/3.11 not found — using system Python"

python3 --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ==============================================================================
# 3.  Create virtual environment in scratch
# ==============================================================================
if [ ! -f "${VENV_DIR}/bin/activate" ]; then
    echo "[setup] Creating venv at ${VENV_DIR} ..."
    python3 -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
echo "[setup] Python: $(which python3)"

# ==============================================================================
# 4.  Install Python packages (skips if already cached)
# ==============================================================================
echo "[setup] Installing packages ..."
pip install --cache-dir "${PIP_CACHE_DIR}" --upgrade pip setuptools wheel
pip install --cache-dir "${PIP_CACHE_DIR}" torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install --cache-dir "${PIP_CACHE_DIR}" \
    transformers accelerate pandas numpy wordfreq tqdm statsmodels matplotlib scipy
echo "[setup] Environment ready."

# ==============================================================================
# 5.  Safe exit trap — print output file locations on any exit
# ==============================================================================
function on_exit {
    echo "[post] Job ended at $(date). Output files:"
    ls -lh "${PROJECT_DIR}/outputs/surprisal/" 2>/dev/null || true
    ls -lh "${PROJECT_DIR}/outputs/entropy/"   2>/dev/null || true
}
trap on_exit EXIT

# ==============================================================================
# 6.  Phase 1 — Data preparation (clone corpus + build processed CSVs)
#     Skipped if outputs already exist (safe to resubmit)
# ==============================================================================
cd "${PROJECT_DIR}"

if [ ! -f "${PROJECT_DIR}/data/processed/stories_words.csv" ]; then
    echo "[run] Phase 1: preparing data ..."
    python3 "${PROJECT_DIR}/scripts/00_prepare_data.py"
    echo "[run] Phase 1 complete."
else
    echo "[run] Phase 1: processed data already present — skipping."
fi

# ==============================================================================
# 7.  Pre-download models sequentially so both GPU tasks share the cache
# ==============================================================================
echo "[run] Pre-caching GPT-2 Medium ..."
python3 - <<'PYEOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained("gpt2-medium")
AutoModelForCausalLM.from_pretrained("gpt2-medium")
print("gpt2-medium cached.")
PYEOF

echo "[run] Pre-caching GPT-2 XL ..."
python3 - <<'PYEOF'
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained("gpt2-xl")
AutoModelForCausalLM.from_pretrained("gpt2-xl")
print("gpt2-xl cached.")
PYEOF

# ==============================================================================
# 8.  Run extraction — Medium (GPUs 0,1) and XL (GPUs 2,3) in parallel
#     set -e is active so we capture exit codes manually for background jobs
# ==============================================================================
echo "[run] Starting Task A: GPT-2 Medium on GPU 0 ..."
(
    CUDA_VISIBLE_DEVICES=0 python3 "${PROJECT_DIR}/scripts/01_extract_surprisal.py" \
        --model gpt2-medium --device cuda
    CUDA_VISIBLE_DEVICES=0 python3 "${PROJECT_DIR}/scripts/02_extract_entropy.py" \
        --model gpt2-medium --device cuda
    echo "[run] Task A: GPT-2 Medium DONE."
) &
PID_A=$!

echo "[run] Starting Task B: GPT-2 XL on GPU 1 ..."
(
    CUDA_VISIBLE_DEVICES=1 python3 "${PROJECT_DIR}/scripts/01_extract_surprisal.py" \
        --model gpt2-xl --device cuda
    CUDA_VISIBLE_DEVICES=1 python3 "${PROJECT_DIR}/scripts/02_extract_entropy.py" \
        --model gpt2-xl --device cuda
    echo "[run] Task B: GPT-2 XL DONE."
) &
PID_B=$!

echo "[run] Waiting for both tasks (A=${PID_A}, B=${PID_B}) ..."
wait ${PID_A}; STATUS_A=$?
wait ${PID_B}; STATUS_B=$?

echo "============================================================"
echo " Task A (Medium) exit status : ${STATUS_A}"
echo " Task B (XL)     exit status : ${STATUS_B}"
echo " End time                    : $(date)"
echo "============================================================"

if [ ${STATUS_A} -ne 0 ] || [ ${STATUS_B} -ne 0 ]; then
    echo "ERROR: one or more extraction tasks failed."
    exit 1
fi

echo "[run] Pipeline finished successfully."
echo ""
echo "Transfer outputs back with:"
echo "  rsync -avz ${USER}@<hpc-hostname>:${PROJECT_DIR}/outputs/ ./outputs/"
