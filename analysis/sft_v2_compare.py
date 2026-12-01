"""Score the data-v2 SFT arms against the base Qwen3.5-4B on TreeBench and v2 dev, both thinking modes.
No API calls; reads runs/ only. Prints markdown tables (used in docs/results/qwen35_4b_sft_data_v2.md).

    PYTHONPATH=src python analysis/sft_v2_compare.py [--json out.json]

Per model: accuracy, questions fixed / broken against the base model (exact McNemar test), median thinking
tokens, answers with no extractable letter, per-category accuracy and, on TreeBench, the share of
perspective answers on the opposite left/right side to the gold answer (the base model's systematic flip).
Run names: train_v2__<name>-<mode>__dev and treebench__<name>__<mode>-fp16 (slurm/eval_v2.sh).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from treebench_failures import merge_runs  # noqa: E402

from vlmbench.datasets import get_dataset  # noqa: E402

ARMS = {"a1_bare": "A1 bare answers", "a2_teacher": "A2 27B traces", "a3_self": "A3 4B self traces",
        "g_hard": "G geometry traces", "g_hard_mhs": "G+MHS", "a2_geo_persp": "A2 + geometry perspective",
        "a2_nothink_traces": "A2 thinking-off traces"}
DEV = Path("/home/bhsshah/vlm-project/data/train_v2/dev")


def run_dir(bench: str, mode: str, arm: str) -> Path:
    if arm == "base":
        if bench == "dev":
            return Path(f"runs/train_v2__base-4b-{mode}__dev")
        return Path("runs/treebench__base-4b__think-fp16" if mode == "think"
                    else "runs/treebench__vllm__Qwen_Qwen3.5-4B__default__nothink-fp16")
    return Path(f"runs/train_v2__sft-{arm}-{mode}__dev" if bench == "dev" else f"runs/treebench__sft-{arm}__{mode}-fp16")


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def side(text: str) -> str | None:
    t = text.lower()
    return "left" if "left" in t else "right" if "right" in t else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out = {}
    for bench, ds in (("treebench", get_dataset("treebench")), ("dev", get_dataset("tbstyle", DEV))):
        samples = {s.question_id: s for s in ds.load_all()}
        for mode in ("think", "nothink"):
            arms = ["base"] + [a for a in ARMS if run_dir(bench, mode, a).joinpath("responses.jsonl").exists()
                               and not (mode == "think" and a == "a1_bare")]  # A1 was trained thinking-off only
            scored = {}
            for arm in arms:
                recs = merge_runs([run_dir(bench, mode, arm)])
                scored[arm] = ({q: bool(recs.get(q)) and not recs[q].get("error") and bool(ds.grade(s, recs[q]))
                                for q, s in samples.items()}, recs)
            base = scored["base"][0]
            cats = sorted({s.category for s in samples.values()})
            head = "| Model | Accuracy | vs base (+fixed / −broken) | McNemar p | Median thinking tokens | No letter |"
            if bench == "treebench":
                head += " Opposite side |"
            print(f"\n#### {'TreeBench (405)' if bench == 'treebench' else 'v2 dev (275)'}, thinking "
                  f"{'on' if mode == 'think' else 'off'}\n")
            print(head + " " + " | ".join(c.split("/")[-1] for c in cats) + " |")
            print("|" + "---|" * (head.count("|") - 1 + len(cats)))
            for arm in arms:
                ok, recs = scored[arm]
                b = sum(ok[q] and not base[q] for q in ok)
                c = sum(base[q] and not ok[q] for q in ok)
                think = sorted((recs.get(q, {}).get("usage") or {}).get("reasoning_tokens") or 0 for q in samples)
                no_letter = sum(1 for q in samples if not recs.get(q) or recs[q].get("extracted") is None)
                per = defaultdict(list)
                for q, s in samples.items():
                    per[s.category].append(ok[q])
                row = {"acc": sum(ok.values()) / len(ok), "fixed": b, "broken": c, "p": mcnemar(b, c),
                       "median_thinking": think[len(think) // 2], "no_letter": no_letter,
                       "per_category": {k: sum(v) / len(v) for k, v in per.items()}}
                cells = [f"**{row['acc']:.1%}**", "—" if arm == "base" else f"+{b} / −{c}",
                         "—" if arm == "base" else f"{row['p']:.3f}", f"{row['median_thinking']:,}", str(no_letter)]
                if bench == "treebench":
                    opp = n = 0
                    for q, s in samples.items():
                        if s.category != "Reasoning/Perspective Transform":
                            continue
                        opts = dict(zip("ABCDEFGH", s.meta["options"]))
                        p = (recs.get(q) or {}).get("extracted")
                        if side(opts[s.answer]) and p in opts and side(opts[p]):
                            n += 1
                            opp += side(opts[p]) != side(opts[s.answer])
                    row["opposite_side"] = opp / n if n else None
                    cells.append(f"{row['opposite_side']:.0%}")
                print(f"| {ARMS.get(arm, 'Base Qwen3.5-4B')} | " + " | ".join(cells) + " | "
                      + " | ".join(f"{row['per_category'][c]:.0%}" for c in cats) + " |")
                out[f"{bench}|{mode}|{arm}"] = row
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
