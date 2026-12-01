#!/usr/bin/env bash

#SBATCH -p a100                                               
#SBATCH -n 1              	                              
#SBATCH -c 16              	                            
#SBATCH --time=00:20:00                                       
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64GB                                              
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=liangwei.zheng@adelaide.edu.au         


set -e
cd /hpcfs/users/a1866823/project/Longitude_multimodal

# sbatch 使用 Slurm 分配的 GPU。直接用 bash 运行时可在这里手动指定。
GPU_ID=""
if [[ -z "${SLURM_JOB_ID:-}" && -n "$GPU_ID" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi

printf 'node=%s CUDA_VISIBLE_DEVICES=%s\n' "${SLURMD_NODENAME:-$(hostname -s)}" "${CUDA_VISIBLE_DEVICES-<unset>}"
/home/a1866823/.conda/envs/rlmoe/bin/python -u - <<'PY'
import torch

available = torch.cuda.is_available()
print(f"PyTorch={torch.__version__} CUDA={torch.version.cuda}")
print(f"CUDA available={available} GPU count={torch.cuda.device_count()}")
if not available:
    raise SystemExit("GPU check failed: PyTorch cannot access CUDA.")
print(f"GPU={torch.cuda.get_device_name(0)}")
torch.empty(1, device="cuda")
print("GPU check passed")
PY

# FFN 宽度和 attention dropout 可用 --backbone-ffn-dim 和 --backbone-attention-dropout 设置。
/home/a1866823/.conda/envs/rlmoe/bin/python -u /hpcfs/users/a1866823/project/Longitude_multimodal/world_next_state_prediction_time_conditioned/train.py \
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
    --batch-size 5 \
    --gradient-accumulation-steps 2 \
    --workers 16 \
    --prefetch-factor 6 \
    --backbone-layers 3 \
    --backbone-dim 512 \
    --backbone-heads 4 \
    --backbone-dropout 0.1 \
    --output "runs/mimic_ihm_smoke_${SLURM_JOB_ID}" \
    --evaluate "$@"
