#!/bin/bash
# RL of the tb3 tool agent from the tool-call SFT checkpoint (B1): GRPO then GSPO (training/rl_agent_loop.py), each
# evaluated as the tb3 agent on dev and all of TreeBench, tested with thinking off and on.
#   GPU=5 WAIT_FOR=rl-a2-off bash training/rl_agent_v1.sh grpo gspo              # thinking off
#   GPU=6 WAIT_FOR=rl-a2-think THINK=1 bash training/rl_agent_v1.sh grpo gspo     # thinking on
# WAIT_FOR: a tmux session to wait for first (the job currently on this GPU).
set -uo pipefail
cd "$(dirname "$0")/.."
source env.local.sh
TRAIN_PY=/home/marafat/venvs/train-qwen35/bin/python
GPU=${GPU:?set GPU}
PORT=${PORT:-1844$GPU}
STEPS=${STEPS:-50}
INIT=${INIT:-checkpoints/b1_teacher_agent/merged}
THINK=${THINK:-}
TAG=b1$([ -n "$THINK" ] && echo -think)
LOG=logs/rl-agent-v1.log
log() { echo "$(date -u +%FT%TZ) [rl-agent-v1 gpu$GPU] $*" | tee -a "$LOG"; }
die() { log "FAILED: $*"; exit 1; }
acc() { python -c "import json;print(json.load(open('runs/$1/summary.json'))['accuracy']['overall']['acc'])"; }

if [ -n "${WAIT_FOR:-}" ]; then
  log "waiting for $WAIT_FOR to finish"
  while tmux has-session -t "$WAIT_FOR" 2>/dev/null; do sleep 60; done
fi
# Optional, machine-specific: if a local GPU holder (training/gpu_hold.sh, not in the repo) runs on this GPU,
# release it while we train and take it back on exit. Without it this does nothing.
HELD=""
if [ -f training/gpu_hold.sh ] && tmux has-session -t "vlm-mini-$GPU" 2>/dev/null; then
  bash training/gpu_hold.sh release "$GPU" || { echo "could not release the holder on GPU $GPU" >&2; exit 1; }
  HELD=1
fi
trap '[ -n "$HELD" ] && bash training/gpu_hold.sh take "$GPU"' EXIT

for algo in "$@"; do
  out=checkpoints/rl_agent_${algo}_${TAG}
  log "training agent $algo from $INIT ($STEPS steps, thinking $([ -n "$THINK" ] && echo on || echo off))"
  CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $TRAIN_PY training/rl_agent_loop.py --algo "$algo" \
    --init "$INIT" --out "$out" --steps "$STEPS" ${THINK:+--thinking} > logs/rl-agent-v1-train-$algo-$TAG.log 2>&1 \
    || die "training agent $algo (see logs/rl-agent-v1-train-$algo-$TAG.log)"
  log "trained agent $algo; serving $out/merged"
  sess=rl-agent-serve-$algo-$TAG; rm -f logs/$sess.out
  tmux new-session -d -s "$sess" "cd $PWD; source env.local.sh; SERVE_ONLY=1 MODEL=$PWD/$out/merged PORT=$PORT GPU_UTIL=0.85 DTYPE=auto \
    VLLM_EXTRA_ARGS='--max-num-seqs 128' NCCL_NVLS_ENABLE=0 CUDA_VISIBLE_DEVICES=$GPU bash slurm/treebench_qwen35_4b_agent.sh 2>&1 | tee logs/$sess.out"
  sleep 10; until grep -qE "serving|vLLM exited|did not come up" logs/$sess.out 2>/dev/null; do sleep 10; done
  grep -q serving logs/$sess.out || die "server for agent $algo did not start"
  for mode in nothink think; do
    CUDA_VISIBLE_DEVICES=$GPU vlmbench run --config configs/train_v1/agent-4b-$mode-dev.yaml --model "vllm:$PWD/$out/merged" \
      -o base_url=http://localhost:$PORT/v1 --run-name "train_v1__rl-agent-${algo}-${TAG}-${mode}__dev" >> "$LOG" 2>&1 || die "dev eval $algo $mode"
    CUDA_VISIBLE_DEVICES=$GPU vlmbench run --config configs/treebench_h100/qwen3.5-4b-agent-tb3-$mode.yaml --model "vllm:$PWD/$out/merged" \
      -o base_url=http://localhost:$PORT/v1 --run-name "treebench__rl-agent-${algo}-${TAG}__${mode}-h100" >> "$LOG" 2>&1 || die "treebench eval $algo $mode"
    log "evaluated agent $algo from $TAG (tested $mode): dev $(acc train_v1__rl-agent-${algo}-${TAG}-${mode}__dev), TreeBench $(acc treebench__rl-agent-${algo}-${TAG}__${mode}-h100)"
  done
  tmux send-keys -t "$sess" C-c; sleep 20
done
log "done"
