#!/bin/bash
#SBATCH --job-name=cr-smoke
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out
# Debug slice, < 30 min: checks GPU, bf16 and the whole train -> predict path on 2k complaints.
source slurm/common.sh
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m complaintrouter.train --model distilbert-base-uncased --run runs/smoke \
    --train-limit 2000 --epochs 0.5 --eval-steps 50 --save-steps 50 --eval-limit 1000 --max-length 128
python -m complaintrouter.evaluate runs/smoke --out reports/smoke --no-plots
