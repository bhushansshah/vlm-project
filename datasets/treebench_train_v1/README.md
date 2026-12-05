# TreeBench-style training data, version 1

Training data for the Qwen3.5-4B SFT and RL experiments in
[docs/results/treebench_h100_sft_rl_ablations.md](../../docs/results/treebench_h100_sft_rl_ablations.md) (section 3).
Built 2026-11-26 on the H100 machine. Text only: the images are not in git (see below).

## questions/

TreeBench-format multiple-choice questions from outside sources (no TreeBench, no SA-1B), labelled with the TreeBench
category each one practises. Made by `training/build_data_v1.py` (seeded; re-running gives the same files).

| File | Questions | Used for |
|---|---|---|
| `sft.jsonl` | 2,950 | SFT pool: teacher and self traces, SFT arms A1–A3, the B1 teacher-agent run |
| `rl.jsonl` | 2,941 | RL prompts (`training/rl_loop.py`, `training/rl_agent_loop.py`) |
| `dev.jsonl` | 447 | dev set for comparing checkpoints (never trained on) |
| `report.json` | | counts per split and category, dedup and overlap checks |

Splits are disjoint by image. Sources: SpatialMQA (COCO), STVQA-7K (Visual Genome), TreeVGR-RL-37K (VisDrone and
V\*-train), plus rendered OCR copies. Fields: `question_id`, `image` (absolute path on the H100 machine), `question`,
`options`, `answer` (letter), `category`, `source`, `default_prompt` (the exact TreeBench-style prompt),
`target_boxes`, `base_image`.

To use them with vlmbench, put a split at `<dir>/questions.jsonl` and run
`vlmbench run --dataset tbstyle --data-dir <dir> ...`. The image paths point to the H100 machine
(`~/vlm_cache/train_data/...` and `data/train_v1/images/...`): on another machine download the sources and re-run
`python training/build_data_v1.py --out data/train_v1` to get the same questions with your paths.

## sft_arms/ (gzip-compressed JSONL)

| File | Examples | What |
|---|---|---|
| `a1_bare.jsonl.gz` | 1,688 | target = the gold letter, thinking off (same questions as A2) |
| `a2_teacher.jsonl.gz` | 1,688 | target = Qwen3.5-27B's correct thinking trace, thinking on |
| `a3_self.jsonl.gz` | 1,592 | target = Qwen3.5-4B's own correct thinking trace, thinking on |
| `b1_teacher_agent.jsonl.gz` | 6,968 | tool-call SFT: one example per assistant turn of 2,029 correct 27B tb3-agent conversations (thinking off). `chat_prompt` is the rendered conversation so far, `images` every image in it (photo, then tool-result images), `target` the turn's text and tool call |
| `*.report.json`, `report_*.json` | | per-category counts and filtering |

A1–A3: made by `training/make_sft_arms.py`. B1: made by `training/make_agent_sft.py` from the saved agent
conversations. Train with `training/sft.py` (`gunzip -k` first). B1's tool-result images are in
`data/agent_dumps/teacher-27b-nothink/images/` on the H100 machine (3.3 GB, not in git). To rebuild them, re-run
the 27B agent with `configs/train_v1/teacher-27b-agent-nothink-sft.yaml`, whose `dump_dir` saves them (step 1 of
`training/tool_sft_v1.sh`).
