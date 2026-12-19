#!/bin/bash
#SBATCH --job-name=cr-distilbert
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# DistilBERT (66M), batch 32, 256 tokens: ~6 GB, ~1.5 h. Resubmit to resume after a TIMEOUT.
source slurm/common.sh
python -m complaintrouter.train --model distilbert-base-uncased --run runs/distilbert \
    --max-length 256 --batch-size 32 --lr 5e-5 --epochs 2 "$@"
