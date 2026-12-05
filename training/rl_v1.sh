#!/bin/bash
# RL stage (docs/plans/treebench_sft_rl_plan.md, section 5): GRPO vs GSPO from the base Qwen3.5-4B (or from an SFT
# checkpoint with INIT=checkpoints/<arm>/merged NAME=<arm>),
# trained with thinking off on the RL pool, then each evaluated like the SFT models (dev + TreeBench, tested with
# thinking off = same mode, and with thinking on = cross-mode).
#   GPU=4 bash training/rl_v1.sh grpo gspo      # arms run one after another on one GPU
#   GPU=4 INIT=checkpoints/a2_teacher/merged NAME=a2 bash training/rl_v1.sh grpo gspo   # SFT -> RL
#   THINK=1 MAXNEW=3072 EXTRA="--gen-prompts 4" ...                                  # RL with thinking on
set -uo pipefail
cd "$(dirname "$0")/.."
source env.local.sh
TRAIN_PY=/home/marafat/venvs/train-qwen35/bin/python
GPU=${GPU:-4}
PORT=${PORT:-18436}
STEPS=${STEPS:-100}
INIT=${INIT:-Qwen/Qwen3.5-4B}
NAME=${NAME:-base}
THINK=${THINK:-}
MAXNEW=${MAXNEW:-256}
EXTRA=${EXTRA:-}
TAG=$NAME$([ -n "$THINK" ] && echo -think)
# Optional, machine-specific: if a local GPU holder (training/gpu_hold.sh, not in the repo) runs on this GPU,
# release it while we train and take it back on exit. Without it this does nothing.
HELD=""
if [ -f training/gpu_hold.sh ] && tmux has-session -t "vlm-mini-$GPU" 2>/dev/null; then
  bash training/gpu_hold.sh release "$GPU" || { echo "could not release the holder on GPU $GPU" >&2; exit 1; }
  HELD=1
fi
trap '[ -n "$HELD" ] && bash training/gpu_hold.sh take "$GPU"' EXIT
LOG=logs/rl-v1.log
log() { echo "$(date -u +%FT%TZ) [rl-v1 gpu$GPU] $*" | tee -a "$LOG"; }
die() { log "FAILED: $*"; exit 1; }

for algo in "$@"; do
  out=checkpoints/rl_${algo}_${TAG}
  log "training $algo from $INIT ($STEPS steps, thinking $([ -n "$THINK" ] && echo on || echo off), max $MAXNEW new tokens)"
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $TRAIN_PY training/rl_loop.py --algo "$algo" \
    --init "$INIT" --out "$out" --steps "$STEPS" --prompts-per-step 8 --steps-per-round 2 --max-new "$MAXNEW" \
    ${THINK:+--thinking} $EXTRA > logs/rl-v1-train-$algo-$TAG.log 2>&1 || die "training $algo (see logs/rl-v1-train-$algo-$TAG.log)"
  log "trained $algo; serving $out/merged"
  sess=rl-v1-serve-$algo-$TAG; rm -f logs/$sess.out
  tmux new-session -d -s "$sess" "cd $PWD; source env.local.sh; SERVE_ONLY=1 MODEL=$PWD/$out/merged PORT=$PORT GPU_UTIL=0.85 DTYPE=auto \
    VLLM_EXTRA_ARGS='--max-num-seqs 128' NCCL_NVLS_ENABLE=0 CUDA_VISIBLE_DEVICES=$GPU bash slurm/treebench_qwen35_4b_agent.sh 2>&1 | tee logs/$sess.out"
  sleep 10; until grep -qE "serving|vLLM exited|did not come up" logs/$sess.out 2>/dev/null; do sleep 10; done
  grep -q serving logs/$sess.out || die "server for $algo did not start"
  for mode in nothink think; do
    vlmbench run --config configs/train_v1/base-4b-$mode-dev.yaml --model "vllm:$PWD/$out/merged" -o base_url=http://localhost:$PORT/v1 \
      --run-name "train_v1__rl-${algo}-${TAG}-${mode}__dev" >> "$LOG" 2>&1 || die "dev eval $algo $mode"
    vlmbench run --config configs/treebench_h100/qwen3.5-4b-$mode.yaml --model "vllm:$PWD/$out/merged" -o base_url=http://localhost:$PORT/v1 \
      --run-name "treebench__rl-${algo}-${TAG}__${mode}-h100" >> "$LOG" 2>&1 || die "treebench eval $algo $mode"
    log "evaluated $algo from $TAG (tested $mode): dev $(python -c "import json;print(json.load(open('runs/train_v1__rl-${algo}-${TAG}-${mode}__dev/summary.json'))['accuracy']['overall']['acc'])"), TreeBench $(python -c "import json;print(json.load(open('runs/treebench__rl-${algo}-${TAG}__${mode}-h100/summary.json'))['accuracy']['overall']['acc'])")"
  done
  tmux send-keys -t "$sess" C-c; sleep 20
done
log "done"
