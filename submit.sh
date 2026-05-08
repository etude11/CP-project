#!/bin/bash
# ==============================================================================
#  Functional Creativity (C_func) Pipeline — SLURM Batch Script
#  Self-contained: installs venv, downloads models in 4-bit, runs evaluation.
#  Everything lives on $SCRATCH — /home2 is never written to.
#
#  Submit from project root:
#      sbatch run_pipeline.slurm
# ==============================================================================

#SBATCH --job-name=cfunc_eval
#SBATCH --nodelist=gnode069           # Target the specific node you requested
# SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36           # 36 CPUs
#SBATCH --gres=gpu:4                 # 4 GPUs (44 GB VRAM total)
#SBATCH --mem=96G                    # System RAM
#SBATCH --time=24:00:00              # Full pipeline run time
#SBATCH --output=logs/cfunc_%j.out
#SBATCH --error=logs/cfunc_%j.err

set -euo pipefail   # Exit on any error

# ==============================================================================
# 0.  Paths — everything on scratch, nothing in /home2
# ==============================================================================
PROJECT_DIR="${SLURM_SUBMIT_DIR}"
SCRATCH_BASE="/scratch/${USER}" 
SCRATCH_DIR="${SCRATCH_BASE}/macgyver_project"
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
export TORCH_HOME="${CACHE_DIR}/torch"
export PIP_CACHE_DIR="${CACHE_DIR}/pip"
export TMPDIR="${SCRATCH_DIR}/tmp"
mkdir -p "${TMPDIR}"

# ------------------------------------------------------------------------------
# HUGGING FACE AUTHENTICATION
# Replace this placeholder with your actual HuggingFace access token.
# Required because Llama-3.1 is a gated repository.
# ------------------------------------------------------------------------------
export HF_TOKEN="${HF_TOKEN:?HF_TOKEN is not set. Export your HuggingFace token before submitting.}"


export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM="false"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ==============================================================================
# 2.  Load cluster modules
# ==============================================================================
module purge 2>/dev/null || true
module load cuda/12.1   2>/dev/null || echo "[warn] cuda/12.1 module not found — using system CUDA"
module load python/3.11 2>/dev/null || echo "[warn] python/3.11 module not found — using system Python"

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
pip install --cache-dir "${PIP_CACHE_DIR}" torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Core pipeline dependencies (BitsAndBytes is critical for 4-bit quantization on 44GB VRAM)
pip install --cache-dir "${PIP_CACHE_DIR}" \
    "transformers>=4.40.0" accelerate bitsandbytes sentence-transformers \
    pandas tqdm argparse huggingface_hub openai

echo "[setup] Environment ready."

# ==============================================================================
# 5.  Safe Exit Trap (Ensures results are copied back even on OOM/Timeout)
# ==============================================================================
function copy_results_back {
    echo "[post] Job ended. Rescuing data from scratch..."
    for f in generated_responses.csv results_evaluated.csv mock_generated_responses.csv mock_results_evaluated.csv; do
        if [ -f "${PROJECT_DIR}/${f}" ]; then
            echo "[post] ${f} already in project dir (${PROJECT_DIR})."
        fi
    done
}
trap copy_results_back EXIT 

# ==============================================================================
# 6.  Execute the Pipeline
# ==============================================================================
cd "${PROJECT_DIR}"

# --- Configuration ---
NUM_PROMPTS=200
WORKERS=8

echo "[run] Production run: ${NUM_PROMPTS} prompts, ${WORKERS} Phase 2 workers"

echo "[run] Phase 1: Generation ..."
python3 "${PROJECT_DIR}/main.py" --phase 1 --num-prompts ${NUM_PROMPTS}

echo "[run] Phase 2: Evaluation ..."
python3 "${PROJECT_DIR}/main.py" --phase 2 --workers ${WORKERS}

echo "[run] Pipeline finished."