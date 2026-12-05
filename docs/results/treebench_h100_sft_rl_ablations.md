# TreeBench on the H100 machine: replication, SFT, RL and tool ablations (Qwen3.5-4B and 27B)

Written 2026-12-05 by Md. Tanvir Arafat (with Claude Code). Branch `tanvir-treebench-h100`. Covers all work done on
the 8×H100 machine from 2026-11-25 to 2026-12-03. Everything here was evaluated on all 405 TreeBench questions.

**Read this first if you are new to this part of the project, or if you are an AI assistant helping a teammate.**
Section 0 says where everything is; sections 2–6 are the experiments and their results; section 7 has the commands to
reproduce them; section 8 lists what is *not* in git and where it lives.

Related documents: [plan and day-by-day run log](../plans/treebench_sft_rl_plan.md) (the SFT/RL design and the first
results as they came in), [teacher and data note](../research_notes/treebench_sft_teacher.md),
[Qwen3.5-4B TreeBench report](qwen35_4b_treebench.md) (Bhushan's baseline and agent runs on the Quadro cluster),
[TreeBench tool study](../TREEBENCH_TOOL_STUDY.md) (how the tb tools were designed),
[data v2 SFT results](qwen35_4b_sft_data_v2.md) (Bhushan's SA-1B training data, a separate line of work).

## Summary

1. **Replication.** On H100 (bf16) the numbers match the earlier Quadro runs within noise. The tb3 tool agent helps
   both sizes: 4B 42.7% → 51.6% (thinking off), 27B 50.1% → 63.2%. Thinking on helps the plain model more than the
   agent.
2. **No-tools SFT does not transfer.** SFT on bare answers (A1), on 27B thinking traces (A2) or on the 4B's own traces
   (A3) raised the in-domain dev set but did not raise TreeBench significantly in the mode it was trained in. The
   only significant gain was cross-mode (A2 trained thinking on, tested thinking off: +5.9).
3. **Tool-call SFT works.** Training the 4B agent on the 27B agent's correct tool-using conversations (B1) gave
   60.2% (+8.6, p = 0.001) with thinking off and 61.5% with thinking on, close to the 27B agent (63.2% / 64.2%,
   not significantly different). Most of the gain is on perspective questions (35% → 55%).
4. **RL (GRPO and GSPO) changed behaviour, not TreeBench accuracy.** From the base model, from A2 and from B1,
   in both training modes, no RL run beat its starting checkpoint significantly on TreeBench, and GRPO and GSPO
   never differed significantly. GSPO with thinking off collapses to letter-only answers (median 2–7 tokens).
5. **Tool ablations.** Only the two perspective tools matter: removing orient and viewpoint costs about 18 points on
   perspective questions (average of 12 4B runs), because without them the agents mix up the person's left and right
   (left/right correct 69% → 47%). Zoom and detect stand in for each other; depth and distance are rarely used and
   not missed. The 27B shows the same perspective loss, but no single ablation is significant for it overall.

## 0. Where things are

| What | Where |
|---|---|
| Training questions (data v1: SFT pool, RL pool, dev) | [`datasets/treebench_train_v1/questions/`](../../datasets/treebench_train_v1/) (see its README) |
| SFT training files (arms A1, A2, A3, B1) | `datasets/treebench_train_v1/sft_arms/*.jsonl.gz` |
| Data builders | `training/build_data_v1.py` (questions), `training/make_sft_arms.py` (A1–A3), `training/make_agent_sft.py` (B1) |
| SFT trainer | `training/sft.py` (LoRA, transformers + PEFT; merges and restores the `mtp.*` weights) |
| RL trainers | `training/rl_loop.py` (no tools), `training/rl_agent_loop.py` (tb3 agent, multi-turn with real tools) |
| Drivers | `training/overnight_v1.sh` (A1–A3), `training/tool_sft_v1.sh` (B1), `training/rl_v1.sh` (RL), `training/rl_agent_v1.sh` (agent RL), `training/ablate_tools.sh` (ablations) |
| Helpers | `training/passrate.py` (pass rate per prompt), `training/logprob_gap.py` (trainer vs vLLM log-prob check), `analysis/treebench_compare.py` (paired comparison of two runs) |
| Eval configs | `configs/treebench_h100/` (TreeBench, 4B and 27B, agent and no-tools, thinking on/off), `configs/train_v1/` (dev set and teacher-trace runs) |
| Agent code | `src/vlmbench/agents/tool_agent.py` (tb3 and tb3m instructions, `dump_dir`), `src/vlmbench/tools/` |
| Run records | `runs/<run>/config.json` and `summary.json` for every run below (responses are not in git yet, see section 8) |

**Run names.** `treebench__<model>__<mode>-h100` is a TreeBench run; `train_v1__<model>-<mode>__dev` is a dev-set
run. `<mode>` is the **test** mode: `nothink` = thinking off, `think` = thinking on. Examples:
`treebench__sft-b1-agent__think-h100` (B1 tested with thinking on), `treebench__rl-agent-gspo-b1-think__nothink-h100`
(GSPO from B1, *trained* with thinking on, *tested* with thinking off), `treebench__abl-b1-no_orient__think-h100`
(B1 without the orient tool, tested with thinking on).

**Training mode vs test mode.** Qwen3.5 has one switch, `enable_thinking`. A model is trained in one mode and can be
tested in either. "Same mode" means the test mode matches the training mode; "cross-mode" means it does not. Tables
say which is which.

## 1. Setup

- Machine: 8× H100 80 GB, CUDA 13. One GPU per job.
- Serving: vLLM 0.34 (`~/venvs/vllm-qwen35`) through `slurm/treebench_qwen35_4b_agent.sh` with `SERVE_ONLY=1`
  (OpenAI-compatible server; qwen3_coder tool parser, qwen3 reasoning parser, up to 48 images per prompt, max length
  131,072). Needed on one GPU: `VLLM_EXTRA_ARGS='--max-num-seqs 64'` (27B) or `128` (4B); `NCCL_NVLS_ENABLE=0`
  for tensor parallel > 1.
- Evaluation: `vlmbench run` with the configs above. The agent is tb3 (six tools: zoom, detect, depth, distance,
  orient, viewpoint; native tool calls; instructions in the system prompt; at most 20 steps). Sampling uses the model
  card's settings: temperature 0.7 with thinking off, 1.0 with thinking on, seed 0.
- Training env: `~/venvs/train-qwen35` (vLLM 0.34, torch 2.14, transformers 5.22.2, PEFT 0.22,
  flash-linear-attention 0.6). TRL was tried and dropped (section 5).
- Statistics: accuracy with Wilson 95% CIs; paired exact McNemar tests on the same 405 questions. At n = 405 a
  change under about 5 points is not significant. Answers are sampled, so two runs of the same model disagree on
  some questions even when nothing changes (section 6.6).

## 2. Replication: 4B and 27B, with and without tools, thinking on and off

| TreeBench, all 405 | Qwen3.5-4B | Qwen3.5-27B |
|---|---|---|
| No tools, thinking off | 42.7% | 50.1% |
| No tools, thinking on | 52.3% | 57.8% |
| tb3 agent, thinking off | 51.6% | 63.2% |
| tb3 agent, thinking on | 54.1% | 64.2% |

The earlier Quadro (float16) runs gave 49.4% (4B no tools, thinking on) and 56.3% (4B agent, thinking on); the H100
bf16 runs above are the reference for everything that follows.

Per category (accuracy %):

| Category (n) | 4B no tools, off | 4B no tools, on | 4B agent, off | 4B agent, on | B1 agent, off | B1 agent, on | 27B no tools, off | 27B no tools, on | 27B agent, off | 27B agent, on |
|---|---|---|---|---|---|---|---|---|---|---|
| Attributes (29) | 48.3 | 69.0 | 75.9 | 58.6 | 65.5 | 69.0 | 65.5 | 58.6 | 65.5 | 75.9 |
| Material (13) | 53.9 | 46.1 | 38.5 | 61.5 | 46.1 | 61.5 | 53.9 | 61.5 | 61.5 | 69.2 |
| OCR (68) | 67.7 | 82.3 | 72.1 | 79.4 | 86.8 | 89.7 | 77.9 | 86.8 | 91.2 | 86.8 |
| Object Retrieval (16) | 75.0 | 75.0 | 62.5 | 68.8 | 81.2 | 81.2 | 75.0 | 75.0 | 81.2 | 93.8 |
| Physical State (23) | 65.2 | 65.2 | 69.6 | 56.5 | 73.9 | 65.2 | 56.5 | 60.9 | 69.6 | 69.6 |
| Comparison (44) | 45.5 | 45.5 | 45.5 | 36.4 | 50.0 | 45.5 | 56.8 | 52.3 | 54.5 | 43.2 |
| Contact and Occlusion (41) | 36.6 | 53.7 | 41.5 | 53.7 | 46.3 | 48.8 | 51.2 | 61.0 | 51.2 | 53.7 |
| Ordering (57) | 26.3 | 40.4 | 35.1 | 33.3 | 38.6 | 31.6 | 33.3 | 52.6 | 36.8 | 36.8 |
| Perspective Transform (85) | 12.9 | 16.5 | 35.3 | 43.5 | 55.3 | 60.0 | 12.9 | 24.7 | 55.3 | 58.8 |
| Spatial Containment (29) | 62.1 | 82.8 | 69.0 | 75.9 | 69.0 | 79.3 | 79.3 | 86.2 | 86.2 | 93.1 |
| **Overall (405)** | **42.7** | **52.3** | **51.6** | **54.1** | **60.2** | **61.5** | **50.1** | **57.8** | **63.2** | **64.2** |

The agent's biggest gain is on Perspective Transform ("from X's point of view, where is Y?"): 13% without tools for
both sizes, 35–60% with the orient and viewpoint tools.

## 3. Training data v1

Built by `training/build_data_v1.py` (seeded, deterministic). TreeBench is never trained on: following TreeVGR,
DeepEyes and Mini-o3, we train on outside data and test on all 405 TreeBench questions. Every item is converted to
TreeBench's prompt format and labelled with the TreeBench category it practises.

| Source | TreeBench category | Notes |
|---|---|---|
| SpatialMQA (COCO) | Perspective Transform | "if you were the man, where is X?" |
| STVQA-7K (Visual Genome) | Perspective, Comparison, Contact and Occlusion, Spatial Containment, Ordering, Object Retrieval | already multiple choice |
| TreeVGR-RL-37K: VisDrone | Ordering (counting in dense high-res scenes) | target boxes kept |
| TreeVGR-RL-37K: V\*-train | Attributes (colour, 4 options) | target boxes kept |
| Rendered copies | OCR | question and options drawn above the image, as TreeBench does |

Splits (disjoint by image): **SFT pool 2,950, RL pool 2,941, dev 447**. 4 training images were dropped as
TreeBench look-alikes (perceptual hash). No SA-1B images (TreeBench's source); no Material or Physical State items.
The dev set has TreeBench's category mix and is used only to compare checkpoints; it is in-domain for the training
data, so dev gains do not imply TreeBench gains (this happened repeatedly, see below).

## 4. SFT

Settings for every arm: LoRA rank 64, alpha 128, all linear layers of the language model, vision tower frozen,
lr 1e-4, 2 epochs, effective batch 32, bf16, loss on assistant tokens only, **no sequence packing** (Qwen3.5's
linear-attention layers leak state across packed samples), merged after training with the `mtp.*` weights copied
back (transformers drops them; vLLM needs them).

### 4.1 No-tools arms: bare answers vs thinking traces

The three arms use the SFT pool. A1 and A2 use the *same* 1,688 questions (those the 27B answered correctly), so they
differ only in the target.

| Arm | Target | Trained in | Examples |
|---|---|---|---|
| A1 bare answers | the gold letter, empty think block | thinking off | 1,688 |
| A2 teacher traces | Qwen3.5-27B's correct thinking traces (≤ 4K tokens) | thinking on | 1,688 |
| A3 self-distillation | the 4B's own correct thinking traces | thinking on | 1,592 |

| Model | TreeBench, tested on | TreeBench, tested off | Dev, on | Dev, off |
|---|---|---|---|---|
| Base 4B | 52.3% | 42.7% | 65.6% | 61.5% |
| A1 bare | 0.0% (cross-mode, broken\*) | 46.4% (same mode, p 0.15) | 0.0%\* | 70.7% |
| A2 teacher traces | 51.6% (same mode, p 0.80) | **48.6% (cross-mode, p 0.006)** | 66.9% | 66.4% |
| A3 self | 51.9% (same mode, p 0.89) | 44.4% (cross-mode, p 0.46) | 68.2% | 60.9% |

\* After bare-answer SFT, the model in thinking mode writes the letter inside the think block and never closes it, so
no answer is extracted.

- No arm beats the base model significantly in its own training mode on TreeBench, while dev rises in all of them.
- The only significant gain is A2 tested with thinking off (+5.9): with the think block closed it reasons in the
  visible reply instead (91% of replies), a cheaper form of visible reasoning.
- Ordering is under-represented: only 37 of 450 ordering questions survived in A2, because both models think too
  long on dense VisDrone counting (543 of 2,950 teacher answers hit the 8K cap).

### 4.2 Tool-call SFT (B1)

Teacher: the Qwen3.5-27B tb3 agent with thinking off, run on the SFT pool with `agent_options.dump_dir` (saves every
conversation with its tool images). It answered 68.8% correctly; 2,029 correct conversations became **6,968
per-turn examples** (one per assistant turn: the conversation so far as the prompt, that turn's text and tool call as
the target; tool results are prompt only, never trained on). LoRA SFT with thinking off, max length 16,384 (longer
examples skipped, not truncated, so no tool image is cut), 436 steps, 3.3 h.

| tb3 agent | Trained in | TreeBench, tested off | TreeBench, tested on | Dev off / on |
|---|---|---|---|---|
| Base 4B agent | – | 51.6% | 54.1% | 63.3% / 62.4% |
| **B1 tool-call SFT** | thinking off | **60.2%** (same mode, +72/−37, p 0.001) | **61.5%** (cross-mode, +67/−37, p 0.004) | 71.4% / 72.5% |
| 27B agent (teacher) | – | 63.2% (vs B1: p 0.18) | 64.2% (vs B1: p 0.27) | – |

- The first significant same-mode TreeBench gain of the study.
- Tool use now looks like the teacher's: 3.8 calls per question (base 5.6, 27B 3.4), no calls to the made-up
  "answer" tool (base: 28), no replies without an answer tag (base: 18).
- Perspective 35.3% → 55.3% (= 27B), OCR 72.1% → 86.8%, object retrieval 62.5% → 81.2%; attributes 75.9% → 65.5%.
- It carries over to thinking mode (+7.4) although trained only with thinking off, and thinking length halves.

## 5. RL: GRPO vs GSPO

### 5.1 Trainer

TRL 1.19 could not be used for Qwen3.5 image RL. Its vLLM path showed a 0.13–0.37 per-token gap between sampling and
training log-probs (healthy is 0.01–0.05). Its transformers path crashed when images of different sizes shared a
batch. So we wrote our own trainers, which sample and score with the same transformers model (ratio exactly 1 on
the first update of each round):

- `training/rl_loop.py` (no tools) and `training/rl_agent_loop.py` (the tb3 agent: whole multi-turn trajectories
  rolled out with the real tools, exactly as at evaluation; loss only on model-written tokens).
- **GRPO:** one ratio per token, clip 0.2 / 0.28, loss averaged over all tokens of the step.
- **GSPO:** one ratio per sequence (the exponential of the mean token log-ratio), clip 3e-4 / 4e-4, loss averaged
  over sequences. In the agent trainer it is computed exactly in two passes, so a long trajectory never has to fit in
  one graph.
- Shared: reward 1 for the gold letter + 0.1 for a readable letter; advantages normalised within each group of G = 8
  samples; 2 optimizer steps per generation round; LoRA r64, lr 1e-5, no KL; prompts from the RL pool.
- No tools: 8 prompts × 8 samples per step; thinking off: 100 steps, max 256 new tokens; thinking on: 50 steps, max
  3,072 new tokens. Agent: 4 prompts × 8 trajectories per step, 50 steps, at most 6 tool calls per trajectory in
  training, max 512 (off) / 2,048 (on) new tokens per turn. Agent runs took 8–20 h each on one H100.

### 5.2 Results (TreeBench; p = exact McNemar against the starting checkpoint in the same test mode)

**No tools, from the base model (trained thinking off)**

| Model | Tested off (same mode) | Tested on (cross-mode) | Dev off / on | Median reply tokens off / on |
|---|---|---|---|---|
| Base 4B | 42.7% | 52.3% | 61.5% / 65.6% | 136 / 2,335 |
| GRPO | 46.2% (p 0.15) | 50.6% (p 0.44) | 69.6% / 69.1% | 137 / 854 |
| GSPO | 45.4% (p 0.25) | 52.1% (p 1.0) | 62.9% / 69.6% | **7** / 1,350 |

**No tools, from A2 (teacher-trace SFT)**

| Model | Trained in | Tested off | Tested on | Dev off / on | Median reply tokens off / on |
|---|---|---|---|---|---|
| A2 (start) | – | 48.6% | 51.6% | 66.4% / 66.9% | 199 / 2,107 |
| GRPO from A2 | thinking off | 47.6% (p 0.72) | 50.4% (p 0.64) | 69.8% / 69.6% | 102 / 782 |
| GSPO from A2 | thinking off | **41.0% (−7.6, p 0.002)** | 51.6% (p 1.0) | 62.4% / 69.1% | **2** / 1,636 |
| GRPO from A2 | thinking on | 46.7% (p 0.40) | 51.9% (p 1.0) | 63.1% / 67.1% | 171 / 964 |
| GSPO from A2 | thinking on | 45.9% (p 0.23) | 50.6% (p 0.73) | 63.5% / 69.8% | 155 / 983 |

**tb3 agent, from B1 (tool-call SFT)**

| Agent | Trained in | Tested off | Tested on | Dev off / on | Tool calls per question, off / on |
|---|---|---|---|---|---|
| B1 (start) | – | 60.2% | 61.5% | 71.4% / 72.5% | 3.8 / 4.1 |
| GRPO from B1 | thinking off | 60.2% (p 1.0) | 60.5% (p 0.73) | 70.5% / 70.9% | 3.5 / 4.0 |
| GSPO from B1 | thinking off | 57.0% (p 0.10) | 58.8% (p 0.25) | 72.3% / 67.3% | 3.1 / 3.2 |
| GRPO from B1 | thinking on | 59.5% (p 0.82) | 58.5% (p 0.24) | 70.0% / 69.4% | 2.4 / 1.9 |
| GSPO from B1 | thinking on | 60.0% (p 1.0) | 60.0% (p 0.59) | 69.1% / 71.1% | 3.7 / 2.1 |

- **No RL run improves TreeBench significantly** over its starting point, in any combination. The one significant
  change is a drop: GSPO from A2, trained and tested with thinking off (−7.6), which collapsed to letter-only replies.
- **GRPO vs GSPO:** never significantly different on TreeBench (agent from B1: p = 0.13, 0.51, 0.91, 0.62 in the four
  train/test combinations).
- **What RL does change is behaviour.** GSPO with thinking off drops the visible reasoning within about 20 steps
  (median 2–7 tokens); GRPO keeps it. RL trained with thinking off shortens thinking when tested with thinking on
  (base: median 2,335 → 854 tokens for GRPO) at the same accuracy. RL trained with thinking on makes the agent use
  fewer tools with thinking on (GRPO: 4.1 → 1.9 calls per question).
- Dev usually rises while TreeBench does not: the RL pool and dev set come from the same sources, TreeBench does not.

## 6. Tool ablations (test mode only, no training)

Each agent was re-tested with tools taken away. Models: Base 4B agent, B1, the four RL agents from B1 (GRPO-B1 and
GSPO-B1 trained thinking off; GRPO-B1t and GSPO-B1t trained thinking on) and the 27B agent, each tested with
thinking off and on. 150 runs in total, all finished 2026-12-03 (`training/ablate_tools.sh`).

### 6.1 Design

| Group | Conditions (tools kept) |
|---|---|
| One tool removed | no zoom, no detect, no depth, no distance, no orient, no viewpoint |
| By kind | generic only (zoom, detect); specialized only (depth, distance, orient, viewpoint) |
| By the categories the tools serve | no perspective pair (orient + viewpoint removed); no 3-D pair (depth + distance removed) |
| Lower bound | no tools (plain question prompt, no agent loop) |

The prompt is `tb3m` (`tb3_masked()` in `tool_agent.py`): tb3 with only the lines that name a missing tool
rewritten, so the model is never told to call a tool it does not have. With all six tools tb3m is word for word
tb3, so the existing full-toolbox runs are the baseline. Example: without viewpoint, "Call viewpoint with X's box and
that facing…" becomes "Work out where Y is from X's own view, using that facing: a person facing the camera has their
left on the image's right and their front toward the camera."

### 6.2 Overall change in TreeBench accuracy (points, against the same agent with all six tools)

| Condition | Mean change, 12 runs of 4B agents | Significant (of 12) | 27B, tested off | 27B, tested on |
|---|---|---|---|---|
| No zoom | −0.4 | 0 | −2.2 | 0.0 |
| No detect | +0.4 | 0 | +2.0 | −0.7 |
| No depth | −0.3 | 0 | +3.0 | +2.5 |
| No distance | −0.4 | 0 | +1.7 | +0.7 |
| No orient | −3.0 | 2 | −0.5 | −4.0 |
| No viewpoint | −4.0 | 4 | −1.7 | −3.0 |
| No 3-D pair (depth, distance) | −0.7 | 1 | +1.5 | +0.2 |
| Specialized only (no zoom, no detect) | −2.9 | 3 | −0.7 | +0.5 |
| Generic only (zoom, detect) | −4.7 | 7 | −4.0 | −4.2 |
| No perspective pair (orient, viewpoint) | −4.8 | 6 | −3.5 | −2.2 |
| No tools (plain prompt) | −7.9 | 9 | −13.1\* | −6.4\* |

\* p < 0.05 (exact McNemar). The 4B column averages 12 runs (6 agents × 2 test modes).

### 6.3 Every run

| Condition | Base 4B off | Base 4B on | B1 off | B1 on | GRPO-B1 off | GRPO-B1 on | GSPO-B1 off | GSPO-B1 on | GRPO-B1t off | GRPO-B1t on | GSPO-B1t off | GSPO-B1t on | 27B off | 27B on |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **All six tools (accuracy %)** | 51.6 | 54.1 | 60.2 | 61.5 | 60.2 | 60.5 | 57.0 | 58.8 | 59.5 | 58.5 | 60.0 | 60.0 | 63.2 | 64.2 |
| No zoom | +1.5 | +1.5 | −1.5 | −2.7 | −0.7 | −0.7 | +0.2 | +1.7 | −2.0 | −2.2 | −2.0 | +1.7 | −2.2 | 0.0 |
| No detect | +2.2 | +1.7 | −2.2 | +0.2 | +3.0 | +0.5 | +2.2 | −1.7 | −2.2 | −0.2 | +1.2 | +0.2 | +2.0 | −0.7 |
| No depth | +2.5 | +1.2 | −2.7 | +0.5 | +0.5 | −2.7 | +2.0 | −0.5 | −2.7 | −1.5 | +1.0 | −0.7 | +3.0 | +2.5 |
| No distance | −0.7 | −1.2 | −1.7 | −1.5 | +0.5 | −3.7 | +3.0 | −2.0 | +1.7 | −0.7 | +1.7 | +0.2 | +1.7 | +0.7 |
| No orient | +1.7 | −4.4 | −1.5 | **−6.7**\* | −3.7 | −3.0 | −0.7 | −4.0 | −3.0 | **−5.7**\* | −2.0 | −3.2 | −0.5 | −4.0 |
| No viewpoint | **−8.9**\* | −2.5 | −3.5 | −4.4 | **−6.7**\* | −1.5 | 0.0 | −2.5 | **−6.4**\* | −2.0 | **−6.7**\* | −2.5 | −1.7 | −3.0 |
| No 3-D pair (depth, distance) | +0.2 | −2.2 | +0.7 | **−5.7**\* | −1.5 | +1.0 | +0.7 | +1.2 | −1.0 | −2.0 | +0.5 | −0.2 | +1.5 | +0.2 |
| Specialized only (no zoom, no detect) | −1.0 | −0.2 | −4.0 | **−5.7**\* | −4.9 | −4.0 | −0.5 | +1.0 | **−6.7**\* | −3.7 | **−5.2**\* | −0.2 | −0.7 | +0.5 |
| Generic only (zoom, detect) | **−9.1**\* | **−8.1**\* | **−6.9**\* | −3.5 | −4.0 | 0.0 | −0.5 | −2.5 | **−5.2**\* | **−5.4**\* | **−5.9**\* | **−5.2**\* | −4.0 | −4.2 |
| No perspective pair (orient, viewpoint) | **−11.6**\* | −2.2 | **−5.4**\* | **−5.7**\* | −2.2 | −4.7 | −4.2 | −2.2 | **−5.9**\* | **−6.4**\* | **−4.7**\* | −2.5 | −3.5 | −2.2 |
| No tools (plain prompt) | **−8.9**\* | −1.7 | **−11.9**\* | **−7.9**\* | **−14.1**\* | −4.9 | **−6.9**\* | −3.7 | **−8.9**\* | **−6.4**\* | **−12.1**\* | **−7.4**\* | **−13.1**\* | **−6.4**\* |

Bold with \* = p < 0.05. Of 140 ablation comparisons, 23 are significant; about 7 would be expected by chance at the
5% level, so read single significant cells as part of a pattern across runs.

### 6.4 By category (average change in points over the 12 runs of 4B agents)

| Condition | Attributes (29) | Material (13) | OCR (68) | Object retrieval (16) | Physical state (23) | Comparison (44) | Contact & occlusion (41) | Ordering (57) | Perspective (85) | Containment (29) |
|---|---|---|---|---|---|---|---|---|---|---|
| No zoom | −8 | −1 | −1 | −1 | −1 | 0 | −2 | −1 | +5 | −2 |
| No detect | 0 | −3 | −2 | −1 | 0 | +1 | +3 | +2 | +2 | −3 |
| No depth | −1 | +2 | −2 | 0 | 0 | 0 | −2 | +2 | 0 | −2 |
| No distance | −3 | −2 | −2 | −1 | −4 | −1 | +1 | +1 | +1 | 0 |
| No orient | −1 | −4 | −2 | +6 | −4 | −3 | −1 | −2 | −8 | −1 |
| No viewpoint | −3 | −1 | −2 | +4 | −1 | −2 | 0 | −1 | −15 | −2 |
| No 3-D pair (depth, distance) | −3 | +1 | −2 | −5 | −4 | +2 | 0 | 0 | +1 | −3 |
| Specialized only (no zoom, no detect) | −10 | −6 | −10 | −4 | −1 | −3 | +1 | −4 | +5 | −3 |
| Generic only (zoom, detect) | 0 | 0 | −3 | +2 | −2 | +3 | 0 | 0 | −21 | 0 |
| No perspective pair (orient, viewpoint) | +1 | +4 | −1 | −2 | −3 | −5 | 0 | −1 | −18 | −1 |
| No tools (plain prompt) | −5 | −3 | −5 | +1 | −1 | +2 | −1 | +1 | −31 | −4 |

Small categories are noisy: one Material question is 7.7 points, one Perspective question 1.2 points.

### 6.5 Why: findings and evidence

- **Perspective needs orient and viewpoint.** 83 of the 85 Perspective questions ask "from X's perspective, in which
  direction is Y?" (75 with the options front left / front right / left rear / right rear). orient reads a person's
  body keypoints and returns which way they face; viewpoint puts everyone on a top-down map turned to that facing and
  reads off front/rear and left/right. 96% of orient calls and 98% of viewpoint calls are on Perspective questions,
  so removing them can only matter there, and that is where the losses are (−8 to −21 points; 15.7 of the 19.5
  questions lost without both are Perspective).
- **The failure is left/right mirroring.** On the 75 four-direction questions each answer can be graded in two halves
  (average of the 12 runs of 4B agents):

| Toolbox | Front/back correct | Left/right correct | Perspective accuracy |
|---|---|---|---|
| All six tools | 78% | 69% | 50.3% |
| No orient | 66% | 65% | 42.1% |
| No viewpoint | 65% | 56% | 35.3% |
| Neither | 65% | 47% | 31.9% |
| Generic only | 64% | 45% | 29.4% |
| No tools | 62% | 29% | 19.2% |

  Without the pair, left/right is a coin flip; with no tools it is worse than chance, because the model answers from
  the camera's left and right instead of the person's. Removing orient costs mostly front/back (the facing);
  removing viewpoint costs left/right (the turning). Even when the prompt states the rule ("a person facing the
  camera has their left on the image's right"), left/right falls to 56%: the agents know the rule but do not apply it
  reliably. Example (tb039, B1, thinking off): with the tools, orient says the man faces the camera and viewpoint says
  the pot is front right (correct). Without them, the model writes "the pot is in his right hand, which is extended
  outwards to his own left side … front-left" (wrong).
- **Zoom and detect cover for each other.** Without zoom, detect calls more than double (0.84 → 1.87 per question);
  without detect, zoom goes 1.87 → 2.78. Both return a picture of a region. Attributes is the one category that needs
  zoom itself (−8 without it). With both gone, the questions about looking closely drop (OCR −10, Attributes −10,
  Material −6), and the trained agents call depth 2.8 times per question instead (B1 thinking off: 2,319 depth calls,
  391 on OCR questions), although depth returns no image. With thinking off, B1 and the RL agents call a tool on 100%
  of questions, so they use whatever is left.
- **Depth and distance are rarely used** (about 0.06 calls per question each; distance 79% on Comparison) and removing
  both changes nothing (−0.7 on average; Comparison and Ordering do not drop).
- **Which agents depend on tools.** With thinking off the full toolbox is worth 7–14 points over no tools, with
  thinking on 2–8 (thinking makes the plain model better while the agent's score barely moves). The trained agents
  depend on tools more than the base model (no tools: −8.4 vs −5.3; specialized only: −3.4 vs −0.6). RL did not
  change this (perspective pair removed: RL agents −4.1, B1 −5.6). The base agent gains slightly without zoom, detect
  or depth (+1.5 to +2.0, not significant); it over-uses tools (3.3 zoom calls per question, 28 calls to a
  non-existent "answer" tool with thinking off).
- **Removed tools are not called** (at most 2 attempts per run), so the tb3m rewrite works.

### 6.6 The 27B, and why its overall changes look small

No single ablation is significant for the 27B; only no tools is (−13.1 off, −6.4 on). But its Perspective loss without
the pair is as large as the 4B's: 55.3% → 35.3% (thinking off) and 58.8% → 34.1% (thinking on); left/right 75% → 51%
and 72% → 56%. The total hides it because answers are sampled: even removing the barely used 3-D pair flips 63–121
answers per run (lost plus gained). Against that churn the perspective change is lopsided (27B thinking on: 34 lost,
13 gained), while the gains in other categories in the same run (Ordering 13 gained vs 6 lost, Comparison 8 vs 4) are
within churn and offset part of the loss. Without zoom and detect, the 27B (thinking on) answers 30% of questions
without any tool (1.2% with the full toolbox) instead of reaching for depth, and scores +0.5 overall.

## 7. How to reproduce

All scripts `source env.local.sh` (not in the repo: activate `.venv`, set `HF_HOME`, `EASYOCR_MODULE_PATH` and
`VLLM_ENV`; write your own) and use `TRAIN_PY=/home/marafat/venvs/train-qwen35/bin/python` (edit for your machine).
Each driver serves the model with vLLM on its own port, evaluates, and logs to `logs/`.

```bash
# data
python training/build_data_v1.py --out data/train_v1                      # questions (needs the sources in ~/vlm_cache/train_data)
# baselines (one GPU; SERVE_ONLY server + vlmbench run), e.g. the 4B agent with thinking on
vlmbench run --config configs/treebench_h100/qwen3.5-4b-agent-tb3-think.yaml
# teacher traces and no-tools SFT arms A1-A3 (dev + TreeBench, both test modes)
bash training/overnight_v1.sh
python training/make_sft_arms.py --out data/sft_arms
# tool-call SFT (B1): 27B agent with dump_dir on the SFT pool, make_agent_sft.py, sft.py, evaluation
GPU=4 bash training/tool_sft_v1.sh
# no-tools RL from the base model, from A2, and with thinking on
GPU=4 bash training/rl_v1.sh grpo gspo
GPU=5 INIT=checkpoints/a2_teacher/merged NAME=a2 bash training/rl_v1.sh grpo gspo
GPU=6 INIT=checkpoints/a2_teacher/merged NAME=a2 THINK=1 STEPS=50 MAXNEW=3072 EXTRA="--gen-prompts 4" bash training/rl_v1.sh grpo gspo
# agent RL from B1, trained thinking off and on
GPU=5 bash training/rl_agent_v1.sh grpo gspo
GPU=6 THINK=1 bash training/rl_agent_v1.sh grpo gspo
# tool ablations (all models, both test modes; skips finished runs)
GPU=5 bash training/ablate_tools.sh base b1 grpo_b1 gspo_b1 grpo_b1t gspo_b1t k27
# paired comparison of any two runs
python analysis/treebench_compare.py --a <run A> --b <run B> --out runs/compare_<name>
```

## 8. What is in git and what is not

| In git (this branch) | Not in git, on the H100 machine under `~/vlm-project` |
|---|---|
| All code, configs and drivers above | `runs/*/responses.jsonl` for these runs (~740 MB; every answer with thinking text and agent traces). The team stores these with Git LFS, which is not installed on this machine yet; they will be added once it is |
| `config.json` and `summary.json` of all 221 runs (TreeBench H100, dev, ablations) | `checkpoints/` (184 GB: merged models for A1–A3, B1, all RL runs) |
| Training questions and SFT files (`datasets/treebench_train_v1/`, 9 MB) | Training images: `~/vlm_cache/train_data` (sources) and `data/train_v1/images` (668 MB, rendered OCR and STVQA copies) |
| | `data/agent_dumps/teacher-27b-nothink` (3.3 GB): the 27B agent's conversations and tool images that B1 trains on |

The question files contain absolute image paths on the H100 machine. To use them elsewhere, re-run
`build_data_v1.py` (same output, your paths) after downloading the sources.

## 9. Open questions and next steps

- RL did not move TreeBench in any setting. Candidates: harder RL prompts (the pass-rate filter between 0 and 1 is
  in `passrate.py` but the runs used the whole pool), more steps, rewards for correct tool use, and Bhushan's
  SA-1B data v2, which is closer to TreeBench than data v1.
- B2 (the 4B's own correct tool trajectories) as a control for B1, to tell teacher knowledge from in-domain practice.
- Generalisation tests from the plan (V\*, HR-Bench 4K) have not been run.
- The thinking-mode split in the ablations is unexplained: with thinking on, removing orient hurts more than
  removing viewpoint (−4.5 vs −2.6); with thinking off it is the reverse (−1.5 vs −5.4).
- Tanvir has interactive HTML write-ups of the SFT study, SFT vs RL, a GRPO/GSPO primer and the tool ablations;
  ask him for the links.
