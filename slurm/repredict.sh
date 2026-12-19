#!/bin/bash
#SBATCH --job-name=cr-repredict
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:29:00
#SBATCH --output=logs/%x-%j.out
# Debug slice, < 30 min: rewrites val/test predictions of the trained models in split order.
source slurm/common.sh
if [ $# -eq 0 ]; then set -- runs/distilbert runs/modernbert; fi
python -m complaintrouter.repredict "$@"
