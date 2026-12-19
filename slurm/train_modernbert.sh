#!/bin/bash
#SBATCH --job-name=cr-modernbert
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# ModernBERT-base (149M), batch 16, 512 tokens: ~12 GB, ~4 h.
# Checkpoints every 2000 steps; if the job ends as TIMEOUT, run `sbatch slurm/train_modernbert.sh` again.
source slurm/common.sh
python -m complaintrouter.train --model answerdotai/ModernBERT-base --run runs/modernbert \
    --max-length 512 --batch-size 16 --lr 3e-5 --epochs 2 "$@"
