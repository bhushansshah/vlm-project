#!/bin/bash
# Evaluate one model in one thinking mode on v2 dev and TreeBench, float16 vLLM on one Quadro RTX 8000.
#   MODEL=/home/bhsshah/vlm-project/checkpoints/sft_v2/a2_teacher/merged NAME=sft-a2_teacher MODE=think PORT=18451 \
#     sbatch --nodelist=quadro1 slurm/eval_v2.sh
# Run names: train_v2__<NAME>-<MODE>__dev and treebench__<NAME>__<MODE>-fp16 (resume if re-run).
# EVALS="treebench" runs only TreeBench (default "dev treebench"); "sft" answers the SFT questions (trace harvesting).
#SBATCH --job-name=eval-v2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
MODEL="${MODEL:?set MODEL to a merged checkpoint or Hub id}"
NAME="${NAME:?set NAME, e.g. sft-a1_bare}"
MODE="${MODE:?set MODE=think|nothink}"
PORT="${PORT:-18451}"
EVALS="${EVALS:-dev treebench}"
VLLM_ENV="${VLLM_ENV:-$HOME/venvs/vllm-cu129}"   # CUDA 12.9 build (Quadro driver 570)
VLOG="logs/vllm_eval_${NAME}_${MODE}_${SLURM_JOB_ID:-local-$$}.log"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then echo "port $PORT is in use on $(hostname)" >&2; exit 1; fi
"$VLLM_ENV/bin/vllm" serve "$MODEL" --port "$PORT" --host 127.0.0.1 --max-model-len 32768 --dtype float16 \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image": 1}' --gpu-memory-utilization 0.85 > "$VLOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null' EXIT
for i in $(seq 1 360); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "vLLM exited; see $VLOG" >&2; exit 1; }
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "vLLM did not come up in 30 min" >&2; exit 1; }
echo "vLLM ready after ~$((i * 5)) s"

for e in $EVALS; do
  case $e in
    dev) cfg=configs/train_v2/base-4b-$MODE-dev.yaml; run=train_v2__${NAME}-${MODE}__dev ;;
    treebench) cfg=configs/train_v2/treebench-$MODE-fp16.yaml; run=treebench__${NAME}__${MODE}-fp16 ;;
    sft) cfg=configs/train_v2/base-4b-$MODE-sft.yaml; run=train_v2__${NAME}-${MODE}__sft ;;  # answers on the SFT questions
    *) echo "unknown eval $e" >&2; exit 1 ;;
  esac
  echo "== $e: $run"
  .venv/bin/vlmbench run --config "$cfg" --model "vllm:$MODEL" -o base_url="http://localhost:$PORT/v1" --run-name "$run"
done
