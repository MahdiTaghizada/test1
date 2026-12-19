#!/bin/bash
#SBATCH --job-name=cr-baseline
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only: TF-IDF + logistic regression baseline.
source slurm/common.sh
python -m complaintrouter.baseline --data data/processed --run runs/baseline "$@"
