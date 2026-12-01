#!/bin/bash

#SBATCH --job-name=world_ihm_ema
#SBATCH -p a100
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=liangwei.zheng@adelaide.edu.au

# set -e
# cd /hpcfs/users/a1866823/project/Longitude_multimodal
PYTHON=/home/a1866823/.conda/envs/RLmoe/bin/python
TASK="ihm"

# sbatch 使用 Slurm 分配的 GPU。直接用 bash 运行时可在这里手动指定。
# GPU_ID=""
# if [[ -z "${SLURM_JOB_ID:-}" && -n "$GPU_ID" ]]; then
#     export CUDA_VISIBLE_DEVICES="$GPU_ID"
# fi

# printf 'node=%s CUDA_VISIBLE_DEVICES=%s\n' "${SLURMD_NODENAME:-$(hostname -s)}" "${CUDA_VISIBLE_DEVICES-<unset>}"
# "$PYTHON" -u - <<'PY'
# import torch

# available = torch.cuda.is_available()
# print(f"PyTorch={torch.__version__} CUDA={torch.version.cuda}")
# print(f"CUDA available={available} GPU count={torch.cuda.device_count()}")
# print(f"GPU={torch.cuda.get_device_name(0)}")
# torch.empty(1, device="cuda")
# print("GPU check passed")
# PY

exec "$PYTHON" -u /hpcfs/users/a1866823/project/Longitude_multimodal/world_next_state_prediction_multitask_EMA/train.py \
    --task "$TASK" \
    --device cuda \
    --image-size 128 \
    --bucket-batches 1 \
    --history-steps 24 \
    --prediction-targets 1 \
    --ema-schedule fixed \
    --ema-decay 0.996 \
    --ema-end 1.0 \
    --image-patch 16 \
    --image-step 8 \
    --ecg-patch 64 \
    --ecg-step 32 \
    --time-scale-hours 24.0 \
    --objective joint \
    --prediction-weight 1.0 \
    --task-weight 1.0 \
    --seed 2026 \
    --lr 0.0003 \
    --weight-decay 0.01 \
    --grad-clip 1.0 \
    --cpu-threads 8 \
    --pin-memory 1 \
    --epochs 20 \
    --batch-size 4 \
    --gradient-accumulation-steps 2 \
    --workers 8 \
    --prefetch-factor 4 \
    --encoder-layers 1 \
    --backbone-layers 3 \
    --backbone-dim 512 \
    --backbone-heads 4 \
    --backbone-dropout 0.1 \
    --evaluate "$@"
