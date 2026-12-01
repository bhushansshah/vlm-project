#!/bin/bash
# Train one SFT arm (LoRA, then merge) of Qwen3.5-4B on data v2, float16 on one Quadro RTX 8000 (no bf16).
#   ARM=a2_teacher sbatch --nodelist=quadro2 slurm/sft_v2_arm.sh
# Arms: a1_bare, a2_teacher, a3_self (built by training/make_sft_arms.py into $ARMS_DIR).
#SBATCH --job-name=sft-v2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
ARM="${ARM:?set ARM=a1_bare|a2_teacher|a3_self}"
ARMS_DIR="${ARMS_DIR:-/home/bhsshah/vlm-project/data/sft_arms_v2}"
CKPT_DIR="${CKPT_DIR:-/home/bhsshah/vlm-project/checkpoints/sft_v2}"
TRAIN_PY="${TRAIN_PY:-$HOME/venvs/train-qwen35-cu12/bin/python}"   # CUDA 12.9 build (Quadro driver 570)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "arm $ARM: $(wc -l < "$ARMS_DIR/$ARM.jsonl") examples -> $CKPT_DIR/$ARM"
"$TRAIN_PY" training/sft.py --data "$ARMS_DIR/$ARM.jsonl" --out "$CKPT_DIR/$ARM" --dtype fp16 "$@"
