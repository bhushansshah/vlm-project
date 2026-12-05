#!/bin/bash
# Tool ablations of the tb3 agent on TreeBench (evaluation only; no training): each model is tested with tools taken
# away, using the tb3m instructions (tb3 with only the lines that name a missing tool rewritten).
#   GPU=5 bash training/ablate_tools.sh b1            # one model, all conditions, thinking off and on
#   GPU=5 GPU_UTIL=0.40 bash training/ablate_tools.sh base b1 grpo_b1   # several models, sharing the GPU
# Models: base, b1, grpo_b1, gspo_b1, grpo_b1t, gspo_b1t (4B), k27 (Qwen3.5-27B; needs a whole GPU).
# Conditions (tools kept), see CONDS below; the full six-tool runs already exist and are the baseline.
# Plain no-tools runs (no agent) are added for models that lack them. Finished runs are skipped (resumable).
# Optional, machine-specific: if a local GPU holder (training/gpu_hold.sh, not in the repo) runs on the GPU, it is
# released at the start and taken back on exit; without it nothing happens.
set -uo pipefail
cd "$(dirname "$0")/.."
source env.local.sh
GPU=${GPU:?set GPU}
PORT=${PORT:-1845$GPU}
GPU_UTIL=${GPU_UTIL:-0.85}
MODES=${MODES:-"nothink think"}
LOG=logs/ablate-tools.log
log() { echo "$(date -u +%FT%TZ) [ablate gpu$GPU] $*" | tee -a "$LOG"; }
die() { log "FAILED: $*"; exit 1; }
acc() { python -c "import json;print(json.load(open('runs/$1/summary.json'))['accuracy']['overall']['acc'])" 2>/dev/null; }
done_run() { [ -f "runs/$1/summary.json" ] && [ "$(python -c "import json;print(json.load(open('runs/$1/summary.json'))['accuracy']['overall']['n'])" 2>/dev/null)" = 405 ]; }

declare -A MODEL=( [base]=Qwen/Qwen3.5-4B [k27]=Qwen/Qwen3.5-27B
  [b1]=$PWD/checkpoints/b1_teacher_agent/merged [grpo_b1]=$PWD/checkpoints/rl_agent_grpo_b1/merged
  [gspo_b1]=$PWD/checkpoints/rl_agent_gspo_b1/merged [grpo_b1t]=$PWD/checkpoints/rl_agent_grpo_b1-think/merged
  [gspo_b1t]=$PWD/checkpoints/rl_agent_gspo_b1-think/merged )
CONDS=(
  "no_zoom:detect,depth,distance,orient,viewpoint"
  "no_detect:zoom,depth,distance,orient,viewpoint"
  "no_depth:zoom,detect,distance,orient,viewpoint"
  "no_distance:zoom,detect,depth,orient,viewpoint"
  "no_orient:zoom,detect,depth,distance,viewpoint"
  "no_viewpoint:zoom,detect,depth,distance,orient"
  "generic_only:zoom,detect"
  "specialized_only:depth,distance,orient,viewpoint"
  "no_perspective_group:zoom,detect,depth,distance"
  "no_3d_group:zoom,detect,orient,viewpoint"
)
HELD=""
if [ -f training/gpu_hold.sh ] && tmux has-session -t "vlm-mini-$GPU" 2>/dev/null; then
  bash training/gpu_hold.sh release "$GPU" || die "could not release the holder on GPU $GPU"
  HELD=1
fi
trap '[ -n "$HELD" ] && bash training/gpu_hold.sh take "$GPU"' EXIT

for m in "$@"; do
  path=${MODEL[$m]:?unknown model $m}
  size=$([ "$m" = k27 ] && echo 27b || echo 4b)
  util=$([ "$m" = k27 ] && echo 0.85 || echo "$GPU_UTIL")
  sess=abl-serve-$m-gpu$GPU; rm -f logs/$sess.out
  log "model $m ($path): starting vLLM at gpu_util $util"
  tmux new-session -d -s "$sess" "cd $PWD; source env.local.sh; SERVE_ONLY=1 MODEL=$path PORT=$PORT GPU_UTIL=$util DTYPE=auto \
    VLLM_EXTRA_ARGS='--max-num-seqs 64' NCCL_NVLS_ENABLE=0 CUDA_VISIBLE_DEVICES=$GPU bash slurm/treebench_qwen35_4b_agent.sh 2>&1 | tee logs/$sess.out"
  sleep 10; until grep -qE "serving|vLLM exited|did not come up" logs/$sess.out 2>/dev/null; do sleep 10; done
  grep -q serving logs/$sess.out || die "server for $m did not start (logs/$sess.out)"
  for mode in $MODES; do
    for c in "${CONDS[@]}"; do
      name=${c%%:*}; tools=${c#*:}
      run="treebench__abl-$m-${name}__$mode-h100"
      done_run "$run" && { log "skip $run (done)"; continue; }
      CUDA_VISIBLE_DEVICES=$GPU vlmbench run --config configs/treebench_h100/qwen3.5-$size-agent-tb3-$mode.yaml \
        --model "vllm:$path" -o base_url=http://localhost:$PORT/v1 -a instructions=tb3m -a "tools=[${tools//,/, }]" \
        --run-name "$run" >> "$LOG" 2>&1 || die "$run"
      log "$m $mode $name: TreeBench $(acc "$run")"
    done
    # plain prompt, no agent (exists already for base and k27)
    if [ "$m" != base ] && [ "$m" != k27 ]; then
      run="treebench__abl-$m-no_tools__$mode-h100"
      if ! done_run "$run"; then
        CUDA_VISIBLE_DEVICES=$GPU vlmbench run --config configs/treebench_h100/qwen3.5-4b-$mode.yaml --model "vllm:$path" \
          -o base_url=http://localhost:$PORT/v1 --run-name "$run" >> "$LOG" 2>&1 || die "$run"
        log "$m $mode no_tools: TreeBench $(acc "$run")"
      fi
    fi
  done
  tmux send-keys -t "$sess" C-c; for i in $(seq 1 30); do tmux has-session -t "$sess" 2>/dev/null || break; sleep 2; done
done
log "done: $*"
