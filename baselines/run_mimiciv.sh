#!/usr/bin/env bash
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --time=04:00:00

set -eu
cd /hpcfs/users/a1866823/project/Longitude_multimodal

PYTHON=/home/a1866823/.conda/envs/rlmoe/bin/python

for model in fusemoe flexmoe; do
    CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u -s -m baselines.train \
        --model "$model" \
        --config configs/baselines_mimiciv.json \
        --data-root /home/a1866823/Project/Dataset/MIMIC-IV/longitudinal_mimic4_ihm_preprocessed \
        --image-timeline-dir /home/a1866823/Project/Dataset/MIMIC-IV/longitudinal_timelines \
        --image-size 128 \
        --index-cache runs/data_cache/ihm48_index.json \
        --device cuda "$@"
done
