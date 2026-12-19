# Sourced by every job script. Slurm copies the submitting shell's environment, so
# submit from a JupyterLab terminal where the team venv is active. Set VENV to
# activate a different one explicitly.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -n "${VENV:-}" ]; then source "$VENV/bin/activate"; fi
mkdir -p logs
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
nvidia-smi -L 2>/dev/null || echo "no GPU in this job"
