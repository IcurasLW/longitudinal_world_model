#!/usr/bin/env bash

#SBATCH -p a100
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --mem=64GB
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=liangwei.zheng@adelaide.edu.au

set -e
cd /hpcfs/users/a1866823/project/Longitude_multimodal

PYTHON=/home/a1866823/.conda/envs/rlmoe/bin/python
# 留空使用当前可见的 GPU。比如可见编号为 0,1,2,3 时，可以填 "1,3"。
GPU_IDS=""
if [[ -n "$GPU_IDS" ]]; then
    IFS=, read -r -a selected_gpus <<< "$GPU_IDS"
    for gpu in "${selected_gpus[@]}"; do
        if [[ -v CUDA_VISIBLE_DEVICES && ",$CUDA_VISIBLE_DEVICES," != *",$gpu,"* ]]; then
            printf 'GPU %s is outside CUDA_VISIBLE_DEVICES=%s\n' "$gpu" "$CUDA_VISIBLE_DEVICES" >&2
            exit 1
        fi
    done
    export CUDA_VISIBLE_DEVICES="$GPU_IDS"
fi

GPU_COUNT=$("$PYTHON" - <<'PY'
import torch

print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
)
printf 'node=%s CUDA_VISIBLE_DEVICES=%s GPU count=%s\n' "${SLURMD_NODENAME:-$(hostname -s)}" "${CUDA_VISIBLE_DEVICES-<unset>}" "$GPU_COUNT"


# batch-size 是每张 GPU 的患者数。
"$PYTHON" -u -m torch.distributed.run --standalone --nproc-per-node="$GPU_COUNT" train_deepspeed.py \
    --device cuda \
    --data-root "/home/a1866823/Project/Dataset/MIMIC-IV/longitudinal_mimic4_ihm_preprocessed" \
    --image-timeline-dir "/home/a1866823/Project/Dataset/MIMIC-IV/longitudinal_timelines" \
    --image-size 128 \
    --index-cache "runs/data_cache/ihm48_index.json" \
    --image-patch 16 \
    --image-step 8 \
    --ecg-patch 64 \
    --ecg-step 32 \
    --time-scale-hours 24.0 \
    --backbone-layers 3 \
    --backbone-dim 256 \
    --backbone-heads 4 \
    --backbone-dropout 0.1 \
    --objective joint \
    --prediction-weight 1.0 \
    --task-weight 1.0 \
    --epochs 20 \
    --batch-size 5 \
    --gradient-accumulation-steps 4 \
    --workers 16 \
    --prefetch-factor 2 \
    --seed 2026 \
    --lr 0.0003 \
    --weight-decay 0.01 \
    --grad-clip 1.0 \
    --cpu-threads 4 \
    --pin-memory 1 \
    --output "runs/mimic_ihm_deepspeed_${SLURM_JOB_ID:-$$}" \
    --evaluate "$@"
