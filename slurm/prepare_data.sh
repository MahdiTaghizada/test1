#!/bin/bash
#SBATCH --job-name=cr-prepare
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only: download (if needed) and build data/processed/{train,val,test}.parquet.
source slurm/common.sh
python -m complaintrouter.data.download --out data/raw
python -m complaintrouter.data.prepare --input data/raw/complaints.csv.zip --out data/processed \
    --train-size 300000 --val-size 50000 --test-size 50000
