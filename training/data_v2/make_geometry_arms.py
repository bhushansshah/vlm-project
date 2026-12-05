"""Build the geometry-trace SFT arms from geometry_traces.py output (hard cases kept, easy ones thinned).

    python training/data_v2/make_geometry_arms.py --questions data/train_v2/sft/questions.jsonl \
        --geometry data/sft_arms_v2/geometry.jsonl --self-run runs/train_v2__self-4b-think__sft \
        --a2 data/sft_arms_v2/a2_teacher.jsonl --out data/sft_arms_v2

- g_hard.jsonl: every perspective, ordering and closer-to-person trace; closer-to-camera (which the 4B already
  gets ~95% right) only where the 4B was wrong, plus --easy-keep random ones it got right.
- g_hard_mhs.jsonl: g_hard plus the 27B's MultihopSpatial traces from the A2 arm (no geometry exists for those).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--geometry", type=Path, required=True)
    ap.add_argument("--self-run", type=Path, required=True)
    ap.add_argument("--a2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--easy-keep", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    gold = {json.loads(l)["question_id"]: json.loads(l)["answer"] for l in open(args.questions)}
    self_ans = {json.loads(l)["question_id"]: json.loads(l)["extracted"] for l in open(args.self_run / "responses.jsonl")}
    geo = [json.loads(l) for l in open(args.geometry)]
    easy = [r for r in geo if r["kind"].startswith("closer_to_camera") and self_ans.get(r["question_id"]) == gold[r["question_id"]]]
    keep_easy = set(r["question_id"] for r in rng.sample(easy, min(args.easy_keep, len(easy))))
    g = [r for r in geo if not r["kind"].startswith("closer_to_camera") or r["question_id"] in keep_easy
         or self_ans.get(r["question_id"]) != gold[r["question_id"]]]
    a2 = [json.loads(l) for l in open(args.a2)]
    mhs = [dict(r, kind="multihopspatial-27b") for r in a2 if r["question_id"].startswith("mhs-")]
    # A2's long 27B traces (keeps the model's thinking length), with the 27B's few generated perspective traces
    # swapped for the geometry ones (the 27B shares the left/right flip on those)
    persp = [r for r in geo if r["kind"].startswith("perspective")]
    persp_ids = {r["question_id"] for r in persp}
    a2_geo = [dict(r, kind="a2-27b") for r in a2 if r["question_id"] not in persp_ids] + persp
    for name, rows in (("g_hard", g), ("g_hard_mhs", g + mhs), ("a2_geo_persp", a2_geo)):
        rows = rows[:]
        rng.shuffle(rows)
        with (args.out / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(name, len(rows), dict(Counter(r["kind"] for r in rows)))


if __name__ == "__main__":
    main()
