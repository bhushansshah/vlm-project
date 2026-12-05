"""Thinking traces written from the stored geometry, for SFT (the "G" arm).

    python training/data_v2/geometry_traces.py --split-dir data/train_v2/sft \
        --labels 'data/train_v2/annotations/labels_*.jsonl' --out data/sft_arms_v2/geometry.jsonl

Why: the 27B teacher shares the 4B's left/right flip on perspective questions (it scores below chance on our
generated ones), so keeping only its correct traces drops almost every perspective question and teaches the
flip nothing. These traces are correct by construction: each one walks from what is visible (where the objects
are, which way the person faces, which object is nearer the camera) to the stored answer, using the same
geometry that made the label. A trace whose reasoning would not reach the stored answer is left out.

Only generated questions (sa1b-generated:*, and their OCR copies) carry geometry. MultihopSpatial items have
human labels only, so they get no trace here.

Each output line matches make_sft_arms.py: {"question_id", "image", "prompt", "target", "thinking": true,
"category", "source", "kind"}; target = "<thinking>\\n</think>\\n\\n<letter>".
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from generate import ORDINALS, plural, where  # noqa: E402
from labels import quadrant, snapped_facing  # noqa: E402

LETTERS = "ABCDEFGHIJK"
SMALL = 0.35  # a component under this share of the larger one is "a little"


def load_labels(pattern: str, images: set[str]) -> dict[str, dict]:
    out = {}
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            img = line[11:line.index('"', 11)] if line.startswith('{"image": "') else None
            if img is None or img in images:
                r = json.loads(line)
                if r["image"] in images:
                    out[r["image"]] = r
    return out


def find(rec: dict, box) -> dict | None:
    for o in rec["objects"]:
        if all(abs(a - b) < 0.11 for a, b in zip(o["box"], box)):
            return o
    return None


def the(desc: str) -> str:
    return desc if desc.lower().startswith(("the ", "a ", "an ")) else f"the {desc}"


def strip_article(desc: str) -> str:
    for a in ("the ", "a ", "an "):
        if desc.lower().startswith(a):
            return desc[len(a):]
    return desc


def lc(s: str) -> str:
    return s[:1].lower() + s[1:] if s[:1].isupper() and not s[1:2].isupper() else s


def image_dir(x: float, z: float, scale: float = 1.0) -> str:
    """Words for a direction on the floor map (x to the image's right, z away from the camera)."""
    parts = []
    for v, pos, neg in ((x, "toward the right side of the image", "toward the left side of the image"),
                        (z, "away from the camera, deeper into the scene", "toward the camera")):
        parts.append((abs(v), pos if v > 0 else neg))
    parts.sort(reverse=True)
    (m1, w1), (m2, w2) = parts
    if m2 < SMALL * m1:
        return w1
    return f"{w1}, and partly {w2}"


def offset_words(dx: float, dz: float) -> str:
    """Where the target is relative to the reference, in image terms."""
    big = max(abs(dx), abs(dz))
    side = ("to the right of them in the image" if dx > 0 else "to the left of them in the image")
    depth = ("farther from the camera than they are" if dz > 0 else "nearer to the camera than they are")
    if abs(dx) < SMALL * big:
        side = "at almost the same left-right position in the image" if abs(dx) < 0.1 * big else \
            ("a little " + side.replace("to the", "to the", 1))
    if abs(dz) < SMALL * big:
        depth = "at roughly the same distance from the camera" if abs(dz) < 0.1 * big else "a little " + depth
    return f"{side}, and {depth}"


# --- perspective ---------------------------------------------------------------------------------------

def facing_used(ref: dict) -> float | None:
    """The facing the label's reasoning can state: the measured angle when the person faces the camera and is
    big enough for the turn side to be trusted (as robust_quadrant does), else straight toward/away."""
    base = snapped_facing(ref.get("facing"))
    if base is None:
        return None
    h = ref["box"][3] - ref["box"][1]
    if base == 180.0 and h >= 200:
        return float(ref["facing"]["angle"]) % 360
    return base


def facing_sentence(f: float, who: str, rng) -> str:
    d = ((f - 180 + 180) % 360) - 180  # 0 = straight toward the camera
    if abs(f % 360) < 1e-6:
        return rng.choice([f"{who} has their back to the camera, so they look the same way the camera does: "
                           "their front points into the scene, and their right is on the right side of the image.",
                           f"{who} is facing away from the camera (I can't see their face). So their view matches "
                           "the camera's: ahead of them is deeper into the scene, and their right is the image's "
                           "right."])
    if abs(d) <= 20:
        return rng.choice([f"{who} is facing the camera (their face is toward us). That mirrors left and right: "
                           "their right side is on the left side of the image, and in front of them means nearer "
                           "the camera.",
                           f"{who} faces the camera, so their front points toward us and their left and right are "
                           "swapped relative to the image: their right hand is on the image's left."])
    ahead = image_dir(math.sin(math.radians(f)), math.cos(math.radians(f)))
    right = image_dir(math.cos(math.radians(f)), -math.sin(math.radians(f)))
    turn = "left" if d > 0 else "right"
    lead = (f"{who} is turned toward the {turn} side of the image, seen mostly from the side"
            if abs(d) > 60 else f"{who} faces the camera but is turned toward the {turn} side of the image")
    return f"{lead}. So in front of them is {ahead}, and their right side points {right}."


def perspective_trace(q, rec, rng) -> tuple[str | None, str]:
    boxes = q["target_boxes"]
    ref, tgt = find(rec, boxes[0]), find(rec, boxes[1])
    if not ref or not tgt or not ref.get("facing"):
        return None, "object not found"
    f = facing_used(ref)
    if f is None:
        return None, "no facing"
    gold = q["options"][LETTERS.index(q["answer"])]
    got, bearing = quadrant(ref["xz"], f, tgt["xz"], 0.0)
    if got != gold:
        return None, "stated facing gives another quadrant"
    names = parse_perspective(q["question"])
    if not names:
        return None, "question not parsed"
    rname, tname = names
    w, h = rec["width"], rec["height"]
    dx, dz = tgt["xz"][0] - ref["xz"][0], tgt["xz"][1] - ref["xz"][1]
    front = abs(bearing) < 90
    right = bearing > 0
    R = the(rname)
    steps = [
        rng.choice([f"I need to take the point of view of {R} and say where {the(tname)} is from there.",
                    f"The question asks for a direction from {R}'s own point of view, not the camera's."]),
        f"First I find {R}: {where(ref['box'], w, h).replace('of the image', 'of the photo')}.",
        f"Then {the(tname)}: {where(tgt['box'], w, h).replace('of the image', 'of the photo')}.",
        facing_sentence(f, R[0].upper() + R[1:], rng),
        f"Now the position of {the(strip_article(tname))}: it is {offset_words(dx, dz)}.",
    ]
    fb = "in front of them" if front else "behind them"
    lr = "on their right" if right else "on their left"
    a = abs(bearing)
    if min(a, 180 - a) < 30 or abs(a - 90) < 30:
        steps.append(f"Turning that into their own frame: it is mainly {lr if abs(a - 90) < 30 else fb}, but also "
                     f"{fb if abs(a - 90) < 30 else lr}.")
    else:
        steps.append(f"Turning that into their own frame: it is {fb} and {lr}.")
    steps.append(f"So the answer is {gold} ({q['answer']}).")
    return "\n\n".join(steps), "ok"


def parse_perspective(question: str) -> tuple[str, str] | None:
    for pre, mid in (("From the perspective of ", ", in which direction is "),
                     ("From the viewpoint of ", ", what is the relative direction of "),
                     ("From the point of view of ", ", where is ")):
        if question.startswith(pre) and mid in question:
            r, t = question[len(pre):].split(mid, 1)
            t = t.removesuffix("?").removesuffix(" located relative to them")
            return r, t
    return None


# --- ordering ------------------------------------------------------------------------------------------

def ordering_trace(q, rec, rng) -> tuple[str | None, str]:
    objs = [find(rec, b) for b in q["target_boxes"]]
    if any(o is None for o in objs):
        return None, "object not found"
    closest = "closest" in q["question"]
    n = len(objs)
    near = [o["near"] for o in objs]
    order = sorted(range(n), key=lambda i: -near[i] if closest else near[i])
    k = order[0]
    if LETTERS[k] != q["answer"]:
        return None, "geometry disagrees with answer"
    cls = q["question"].split("which ", 1)[1].split(" ", 1)[0] if "which " in q["question"] else ""
    direction = "left to right" if "left to right" in q["question"] else "right to left"
    w, h = rec["width"], rec["height"]
    noun = plural(objs[0]["label"])
    steps = [f"I need to count the {noun} from {direction} and find the one "
             f"{'closest to' if closest else 'farthest from'} the camera.",
             f"I can see {n} {noun}. Going from {direction}: "
             + "; ".join(f"the {ORDINALS[i]} is {where(o['box'], w, h).replace(' of the image', '')}"
                         for i, o in enumerate(objs)) + "."]
    bottoms = [o["box"][3] for o in objs]
    heights = [o["box"][3] - o["box"][1] for o in objs]
    cues = []
    best = max if closest else min
    if bottoms[k] == best(bottoms):
        cues.append("sits lowest in the frame" if closest else "sits highest in the frame")
    if heights[k] == best(heights):
        cues.append("looks the largest" if closest else "looks the smallest")
    cue = (" It " + " and ".join(cues) + ".") if cues else ""
    rank = ", then ".join(f"the {ORDINALS[i]}" for i in order)
    steps.append(f"Comparing how far each one is from the camera, from "
                 f"{'nearest to farthest' if closest else 'farthest to nearest'}: {rank}.{cue}")
    steps.append(f"So the {ORDINALS[k]} one is {'closest to' if closest else 'farthest from'} the camera: "
                 f"{q['answer']}.")
    return "\n\n".join(steps), "ok"


# --- comparison ----------------------------------------------------------------------------------------

def name_of(q, letter_or_text: str) -> str:
    return lc(letter_or_text)


def closer_camera_trace(q, rec, rng) -> tuple[str | None, str]:
    a, b = (find(rec, x) for x in q["target_boxes"][:2])
    if not a or not b:
        return None, "object not found"
    body = q["question"].split("closer to the camera, ", 1)[1].removesuffix("?")
    na, nb = body.split(", or ", 1)
    closer, farther, nc, nf = (a, b, na, nb) if a["near"] > b["near"] else (b, a, nb, na)
    gold = q["options"][LETTERS.index(q["answer"])]
    if strip_article(gold).lower() not in nc.lower():
        return None, "geometry disagrees with answer"
    w, h = rec["width"], rec["height"]
    cue = " Its base is lower in the frame, closer to the bottom edge." if closer["box"][3] > farther["box"][3] else ""
    steps = [f"I need to compare how far {the(na)} and {the(nb)} are from the camera.",
             f"{the(na)[0].upper() + the(na)[1:]} is {where(a['box'], w, h)}; {the(nb)} is {where(b['box'], w, h)}.",
             f"Judging by the depth of the scene, {the(nc)} is clearly nearer to the camera, and {the(nf)} is "
             f"farther back.{cue}",
             f"They are not at about the same distance, and it can be determined. So the answer is {lc(gold)} "
             f"({q['answer']})."]
    return "\n\n".join(steps), "ok"


def closer_person_trace(q, rec, rng) -> tuple[str | None, str]:
    p, a, b = (find(rec, x) for x in q["target_boxes"][:3])
    if not p or not a or not b:
        return None, "object not found"
    body = q["question"].split("closer to ", 1)[1].removesuffix("?")
    np_, rest = body.split(": ", 1)
    na, nb = rest.split(", or ", 1)
    da, db = math.dist(p["xz"], a["xz"]), math.dist(p["xz"], b["xz"])
    nc = na if da < db else nb
    gold = q["options"][LETTERS.index(q["answer"])]
    if strip_article(gold).lower() not in nc.lower():
        return None, "geometry disagrees with answer"
    w, h = rec["width"], rec["height"]
    P = the(np_)

    (xa, za), (xb, zb) = ((abs(o["xz"][0] - p["xz"][0]), abs(o["xz"][1] - p["xz"][1])) for o in (a, b))
    A, B = the(na), the(nb)

    def compare(va, vb, what):
        hi, lo = max(va, vb), min(va, vb)
        if hi < 1e-6 or lo / hi > 0.75:
            return f"{what}, the two are about equally far from them"
        big, small = (A, B) if va > vb else (B, A)
        return f"{what}, {big} is {'much ' if hi > 2.5 * lo else ''}farther from them than {small}"

    side = compare(xa, xb, "Sideways (left-right across the scene)")
    depth = compare(za, zb, "In depth (toward or away from the camera)")
    dom = "depth" if max(za, zb) - min(za, zb) > max(xa, xb) - min(xa, xb) else "sideways"
    a_closer_on_dom = (za < zb) if dom == "depth" else (xa < xb)
    if a_closer_on_dom != (da < db):
        return None, "dominant gap disagrees with distance"
    ratio = max(da, db) / min(da, db)
    steps = [f"The question asks about real distances in the scene, so depth matters, not just how far apart "
             f"things look in the image.",
             f"{P[0].upper() + P[1:]} is {where(p['box'], w, h)}. {A[0].upper() + A[1:]} is "
             f"{where(a['box'], w, h)}, and {B} is {where(b['box'], w, h)}.",
             f"{side}.", f"{depth}.",
             f"The {dom} difference is the larger one, so overall {the(nc)} is {'much ' if ratio > 2 else ''}"
             f"closer to {P}.",
             f"So the answer is {lc(gold)} ({q['answer']})."]
    return "\n\n".join(steps), "ok"


# --- assembly ------------------------------------------------------------------------------------------

BUILDERS = {"perspective": perspective_trace, "ordering_closest": ordering_trace,
            "ordering_farthest": ordering_trace, "closer_to_camera": closer_camera_trace,
            "closer_to_person": closer_person_trace}


def ocr_prefix(q) -> str:
    listed = "; ".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q["options"]))
    return (f"The question is written on the image itself. It reads: \"{q['question']}\" "
            f"The options are: {listed}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", type=Path, required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    qs = [json.loads(l) for l in open(args.split_dir / "questions.jsonl")]
    gen = [q for q in qs if q["source"].startswith("sa1b-generated:")]
    recs = load_labels(args.labels, {q["base_image"] for q in gen})
    stats, out = Counter(), []
    for q in gen:
        kind = q["source"].split(":", 1)[1]
        ocr = kind.endswith("+ocr")
        kind = kind.removesuffix("+ocr")
        rec = recs.get(q["base_image"])
        qq = dict(q, target_boxes=q["target_boxes"][:-1]) if ocr else q  # an OCR copy's last box is the text
        trace, why = (None, "no labels") if rec is None else BUILDERS[kind](qq, rec, rng)
        stats[(kind + ("+ocr" if ocr else ""), why)] += 1
        if trace is None:
            continue
        if ocr:
            trace = ocr_prefix(q) + "\n\n" + trace
        out.append({"question_id": q["question_id"], "image": q["image"], "prompt": q["default_prompt"],
                    "target": f"{trace}\n</think>\n\n{q['answer']}", "thinking": True, "category": q["category"],
                    "source": q["source"], "kind": kind + ("+ocr" if ocr else "")})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"{len(out)} traces from {len(gen)} generated questions -> {args.out}")
    for (k, why), n in sorted(stats.items()):
        print(f"  {k:28s} {why:40s} {n}")


if __name__ == "__main__":
    main()
