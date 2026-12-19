#!/bin/bash
#SBATCH --job-name=cr-evaluate
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# CPU only: calibration, thresholds, plots and the comparison table.
source slurm/common.sh
# Run folders default to runs/baseline, runs/distilbert and runs/modernbert (set in evaluate.py),
# so options alone keep them: sbatch slurm/evaluate.sh --target-precision 0.9 --out reports/p90
# --out reports comes first so an --out passed to the script overrides it.
python -m complaintrouter.evaluate --out reports "$@"
