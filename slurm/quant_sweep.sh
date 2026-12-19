#!/bin/bash
#SBATCH --job-name=cr-quant-sweep
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# CPU only: compare int8 quantisation settings against models/router/model_fp32.onnx.
source slurm/common.sh
export ROUTER_THREADS=${SLURM_CPUS_PER_TASK:-4}
python -m complaintrouter.quant_sweep --model-dir models/router "$@"
