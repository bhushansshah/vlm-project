"""GRPO / GSPO for the tb3 tool agent (Qwen3.5-4B, multi-turn, real tools), thinking on or off.

    CUDA_VISIBLE_DEVICES=6 python training/rl_agent_loop.py --algo grpo --init checkpoints/b1_teacher_agent/merged \
        --out checkpoints/rl_agent_grpo_b1

Each sample is a whole agent trajectory, rolled out exactly as the tb3 agent runs at evaluation
(src/vlmbench/agents/tool_agent.py with protocol=native, instructions_in=system): system prompt = tb3 instructions
with the six tool definitions (Qwen3.5's chat template), user turn = the photo and the question; each model turn is
either a native tool call (<tool_call><function=...>), which is executed by the real tools, then answered by a
"tool" turn (result text) and a user turn (result images + "You have N tool call(s) left."), or the final reply.
Calls to unknown tools and exact repeats get the agent's own error messages.

Training signal: reward = 1 for the gold letter in the final reply (+0.1 for a readable letter); a trajectory that
makes more than --max-calls calls gets reward 0 (stopped); one whose turn is cut off at --max-new tokens is left out
of the loss. Loss is on model-written tokens only (tool results are context). Advantages are normalised within each
group of G trajectories of one question.
- grpo: token ratios, clip 0.2 / 0.28, loss averaged over all model tokens of the step.
- gspo: one ratio per trajectory, exp(mean over all its model tokens of (logp - logp_old)), clip 3e-4 / 4e-4,
  loss averaged over trajectories. Computed exactly in two passes (ratio without gradient, then per-turn backward
  with the resulting coefficient), so a long trajectory never has to fit in one graph.
Sampling and scoring use the same transformers model, so ratios are exactly 1 on the first update of each round.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from PIL import Image

from rl_loop import LORA_TARGETS, reward  # same folder

CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def parse_call(text: str):
    """(name, arguments) of the first native tool call in a reply, or None."""
    m = CALL.search(text)
    if not m:
        return None
    args = {}
    for k, v in PARAM.findall(m.group(2)):
        try:
            args[k] = json.loads(v)
        except json.JSONDecodeError:
            args[k] = v
    return m.group(1), args, m.start(), len(CALL.findall(text))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=["grpo", "gspo"], required=True)
    ap.add_argument("--init", default="checkpoints/b1_teacher_agent/merged")
    ap.add_argument("--data", type=Path, default=Path("data/train_v1/rl/questions.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--steps-per-round", type=int, default=2)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=None, help="per turn; default 512 (thinking off) / 2048 (on)")
    ap.add_argument("--max-calls", type=int, default=6, help="tool calls per trajectory in training")
    ap.add_argument("--agent-max-steps", type=int, default=20, help="the agent's budget shown in its notes (as at eval)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    max_new = args.max_new or (2048 if args.thinking else 512)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from vlmbench.agents.tool_agent import INSTRUCTIONS, TB3_TOOLS
    from vlmbench.tools import ToolContext, ToolError, build_tools

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = [json.loads(line) for line in args.data.open()]
    random.Random(args.seed).shuffle(rows)
    tools = {t.name: t for t in build_tools(list(TB3_TOOLS), {})}
    tool_specs = [{"type": "function", "function": t.spec()} for t in tools.values()]

    proc = AutoProcessor.from_pretrained(args.init)
    model = AutoModelForImageTextToText.from_pretrained(args.init, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    eos_ids = {proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), proc.tokenizer.eos_token_id}
    pad_id = proc.tokenizer.pad_token_id or 0
    lo, hi = (0.2, 0.28) if args.algo == "grpo" else (3e-4, 4e-4)
    args.out.mkdir(parents=True, exist_ok=True)
    log_f = (args.out / "log.jsonl").open("w")

    def render(conv):
        return proc.apply_chat_template(conv, tools=tool_specs, add_generation_prompt=True, tokenize=False,
                                        enable_thinking=args.thinking)

    def encode(text, images):
        return {k: v.cuda() for k, v in proc(text=[text], images=images or None, return_tensors="pt").items()}

    def turn_logps(text, images, gen):
        """Log-probs of one turn's generated tokens (1 x T) given that turn's rendered context."""
        enc = encode(text, images)
        T = gen.shape[0]
        ids = torch.cat([enc["input_ids"], gen[None]], 1)
        kw = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "logits_to_keep": T + 1}
        if "pixel_values" in enc:
            kw.update(pixel_values=enc["pixel_values"], image_grid_thw=enc["image_grid_thw"],
                      mm_token_type_ids=torch.cat([enc["mm_token_type_ids"], torch.zeros_like(gen)[None]], 1))
        logits = model(**kw).logits[:, :-1].float()
        return torch.log_softmax(logits, -1).gather(2, gen[None, :, None])[..., 0][0]

    def generate_turns(texts, image_lists):
        """Sample one turn for several trajectories at once (left-padded batch, each with its own images).
        Falls back to one trajectory at a time if a batch fails. Returns the generated ids per trajectory."""
        if len(texts) > 1:
            side = proc.tokenizer.padding_side
            proc.tokenizer.padding_side = "left"
            try:
                enc = {k: v.cuda() for k, v in proc(text=texts, images=[im for ims in image_lists for im in ims] or None,
                                                    padding=True, return_tensors="pt").items()}
                with torch.no_grad():
                    out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                         max_new_tokens=max_new, use_cache=True, pad_token_id=pad_id)
                return [out[i, enc["input_ids"].shape[1]:] for i in range(len(texts))]
            except (RuntimeError, ValueError) as e:  # e.g. a multi-image batch the model cannot pad
                print(f"batched generation failed ({type(e).__name__}: {str(e)[:120]}); falling back", flush=True)
            finally:
                proc.tokenizer.padding_side = side
        gens = []
        for text, ims in zip(texts, image_lists):
            enc = encode(text, ims)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                     max_new_tokens=max_new, use_cache=True, pad_token_id=pad_id)
            gens.append(out[0, enc["input_ids"].shape[1]:])
        return gens

    def rollout(r):
        """G trajectories for one question. Returns a list of dicts with turns and reward."""
        photo = Image.open(r["image"]).convert("RGB")
        intro = INSTRUCTIONS["tb3"].format(width=photo.width, height=photo.height, tools="", examples="",
                                           max_steps=args.agent_max_steps)
        trajs = []
        for _ in range(args.G):
            trajs.append({"conv": [{"role": "system", "content": [{"type": "text", "text": intro}]},
                                   {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["default_prompt"]}]}],
                          "images": [photo], "turns": [], "done": False, "final": None, "truncated": False,
                          "calls": 0, "seen": {}, "ctx": ToolContext(image=photo)})
        while True:
            active = [t for t in trajs if not t["done"]]
            if not active:
                break
            texts = [render(t["conv"]) for t in active]
            gens = generate_turns(texts, [t["images"] for t in active])
            for t, text, gen in zip(active, texts, gens):
                ends = [j for j, tok in enumerate(gen.tolist()) if tok in eos_ids]
                if not ends:
                    t["truncated"] = t["done"] = True
                    t["turns"].append((text, list(t["images"]), gen))
                    continue
                gen = gen[: ends[0] + 1]
                t["turns"].append((text, list(t["images"]), gen))
                reply = proc.tokenizer.decode(gen[:-1])
                content = reply.split("</think>")[-1].strip()
                call = parse_call(content)
                if call is None:  # the final reply
                    t["final"], t["done"] = content, True
                    continue
                if t["calls"] >= args.max_calls:  # over the training budget: stop with reward 0
                    t["final"], t["done"] = "", True
                    continue
                name, cargs, start, n_calls = call
                t["calls"] += 1
                key = json.dumps({"name": name, "arguments": cargs}, sort_keys=True)
                images = []
                if key in t["seen"]:
                    obs = (f"You already made this exact call at step {t['seen'][key]}; "
                           "its result is above. Try something different or answer.")
                elif name not in tools:
                    obs = (f"Error: unknown tool '{name}'. Available: {', '.join(tools)}. "
                           "To give your final answer, do not call a tool: write <answer>...</answer>.")
                else:
                    t["seen"][key] = t["calls"]
                    try:
                        res = tools[name](t["ctx"], cargs)
                        obs, images = res.text, list(res.images)
                    except ToolError as e:
                        obs = f"Error: {e}"
                    except Exception as e:  # noqa: BLE001 - a broken tool must not end the episode
                        obs = f"Error: the {name} tool failed ({type(e).__name__}: {e})."
                left = args.agent_max_steps - t["calls"]
                note = (f"You have {left} tool call(s) left." if left else
                        "You have no tool calls left. Give your final answer inside <answer></answer>.")
                if n_calls > 1:
                    note = (f"You made {n_calls} tool calls in one reply; only the first was run. Call one tool "
                            "per reply. " + note)
                thought = content[:start].strip()
                t["conv"].append({"role": "assistant", "content": thought,
                                  "tool_calls": [{"type": "function", "function": {"name": name, "arguments": cargs}}]})
                t["conv"].append({"role": "tool", "content": obs})
                t["conv"].append({"role": "user", "content": [*({"type": "image"} for _ in images), {"type": "text", "text": note}]})
                t["images"] += images
        out = []
        for t in trajs:
            c, f = (0.0, 0.0) if t["truncated"] or not t["final"] else reward(t["final"], r["options"], r["answer"], False)
            out.append({"turns": t["turns"], "reward": c + f, "correct": c, "truncated": t["truncated"],
                        "calls": t["calls"], "tokens": sum(int(g.shape[0]) for _, _, g in t["turns"])})
        rew = torch.tensor([o["reward"] for o in out])
        adv = (rew - rew.mean()) / (rew.std() + 1e-4)
        for o, a in zip(out, adv.tolist()):
            o["adv"] = 0.0 if o["truncated"] else a
            with torch.no_grad():
                o["old"] = [turn_logps(text, imgs, gen) for text, imgs, gen in o["turns"]] if o["adv"] else None
        return out

    step, cursor, t0 = 0, 0, time.time()
    for rnd in range(math.ceil(args.steps / args.steps_per_round)):
        model.eval()
        groups = []
        for _ in range(args.steps_per_round * args.prompts_per_step):
            r = rows[cursor % len(rows)]
            cursor += 1
            groups.append(rollout(r))
        model.train()
        for s in range(args.steps_per_round):
            chunk = [tr for g in groups[s * args.prompts_per_step:(s + 1) * args.prompts_per_step] for tr in g]
            learn = [tr for tr in chunk if tr["adv"]]
            n_tok = sum(tr["tokens"] for tr in learn) or 1
            n_seq = len(learn) or 1
            clipped, ratio_dev = 0.0, 0.0
            for tr in learn:
                A = tr["adv"]
                if args.algo == "gspo":  # pass 1: the trajectory's ratio, without gradient
                    with torch.no_grad():
                        diffs = torch.cat([turn_logps(tx, im, gn) - old for (tx, im, gn), old in zip(tr["turns"], tr["old"])])
                    s_i = float(torch.exp(diffs.mean()))
                    ratio_dev += abs(s_i - 1) / n_seq
                    if (A > 0 and s_i > 1 + hi) or (A < 0 and s_i < 1 - lo):
                        clipped += 1 / n_seq
                        continue  # clipped: no gradient from this trajectory
                    coef = A * s_i / tr["tokens"]
                for (tx, im, gn), old in zip(tr["turns"], tr["old"]):
                    lp = turn_logps(tx, im, gn)
                    if args.algo == "grpo":
                        ratio = torch.exp(lp - old)
                        surr = torch.minimum(ratio * A, torch.clamp(ratio, 1 - lo, 1 + hi) * A)
                        loss = -surr.sum() / n_tok
                        clipped += float(((ratio < 1 - lo) | (ratio > 1 + hi)).float().sum()) / n_tok
                        ratio_dev += float((ratio - 1).abs().sum()) / n_tok
                    else:  # pass 2: d/dθ of -(A * s) = -(A * s / |y|) * sum_t d lp_t
                        loss = -(coef * lp.sum()) / n_seq
                    loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0))
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            rec = {"step": step, "round": rnd, "off_policy": s > 0,
                   "reward_correct": sum(tr["correct"] for tr in chunk) / len(chunk),
                   "trajectories_with_signal": len(learn), "of": len(chunk),
                   "clip_frac": clipped, "mean_abs_ratio_minus_1": ratio_dev,
                   "calls_per_traj": sum(tr["calls"] for tr in chunk) / len(chunk),
                   "tokens_per_traj": sum(tr["tokens"] for tr in chunk) / len(chunk),
                   "truncated": sum(tr["truncated"] for tr in chunk) / len(chunk), "grad_norm": gnorm,
                   "elapsed_min": round((time.time() - t0) / 60, 1)}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(json.dumps(rec), flush=True)
            if step >= args.steps:
                break
        if step >= args.steps:
            break

    model.save_pretrained(args.out / "adapter")
    (args.out / "run_args.json").write_text(json.dumps({**vars(args), "data": str(args.data), "out": str(args.out),
                                                        "max_new": max_new, "clip": [lo, hi]}, indent=1))
    merged = model.merge_and_unload()
    merged.save_pretrained(args.out / "merged", safe_serialization=True)
    proc.save_pretrained(args.out / "merged")
    from sft import copy_unloaded_weights  # same folder

    copy_unloaded_weights(args.init, args.out / "merged")


if __name__ == "__main__":
    main()
