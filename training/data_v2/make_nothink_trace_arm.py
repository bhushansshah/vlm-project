"""SFT arm from a fine-tuned model's THINKING-OFF answers, moved inside the think block.

    python training/data_v2/make_nothink_trace_arm.py --data-dir data/train_v2/sft \
        --run runs/train_v2__sft-a2_teacher-nothink__sft --out data/sft_arms_v2/a2_nothink_traces.jsonl

Idea: with thinking off, the model's visible answer often holds a short, committed piece of visual reasoning
("Look at each option: ... so the answer is B"). Those answers are kept when they are correct, finished, long
enough to be reasoning (at least --min-words words, so bare letters are dropped) and at most
--max-tokens output tokens; the visible text becomes the thinking and the gold letter follows the think block:
    target = "<visible answer>\\n</think>\\n\\n<letter>", thinking on.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from vlmbench.datasets import get_dataset
from vlmbench.runner import read_records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-words", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()
    ds = get_dataset("tbstyle", args.data_dir)
    samples = {s.question_id: s for s in ds.load_all()}
    why, rows = Counter(), []
    for qid, r in read_records(args.run / "responses.jsonl").items():
        s = samples.get(qid)
        text = (r.get("response") or "").strip()
        n_tok = (r.get("usage") or {}).get("output_tokens") or 0
        if s is None or r.get("error"):
            why["missing/error"] += 1
        elif not ds.grade(s, r):
            why["wrong"] += 1
        elif r.get("finish_reason") != "stop":
            why["cut off"] += 1
        elif len(text.split()) < args.min_words:
            why[f"under {args.min_words} words"] += 1
        elif n_tok > args.max_tokens or "ground truth" in text.lower():
            why["too long"] += 1
        else:
            why["kept"] += 1
            rows.append({"question_id": qid, "image": s.image_path, "prompt": s.meta["default_prompt"],
                         "target": f"{text}\n</think>\n\n{s.answer}", "thinking": True, "category": s.category,
                         "n_words": len(text.split())})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} examples -> {args.out}")
    print(" ", dict(why))
    print("  per category:", dict(Counter(r["category"].split("/")[-1] for r in rows)))
    if rows:
        print("  words: median", statistics.median(r["n_words"] for r in rows), "max", max(r["n_words"] for r in rows))


if __name__ == "__main__":
    main()
