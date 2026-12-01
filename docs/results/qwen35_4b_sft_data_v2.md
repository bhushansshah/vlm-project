# Qwen3.5-4B supervised fine-tuning on data v2: what we tried and what happened

Period: 27 November – 1 December 2026. Branch `treebench-data-v2`. All numbers below come from the run files
in `runs/` and can be recomputed with `analysis/sft_v2_compare.py` (tables in [section 9](#9-full-result-tables)).

## Summary

- **Best model so far: "A2 + geometry perspective", 57.5% on TreeBench with thinking on**, against 51.4% for the
  base Qwen3.5-4B (+63 fixed / −38 broken, McNemar p = 0.017). That is level with the 27B teacher without tools
  (57.8%). It was trained on the 27B's reasoning traces, with the perspective questions' traces replaced by
  traces written from our own geometry.
- **Best thinking-off model: A1 (bare answers), 51.4% on TreeBench** against 42.5% for the base model
  (p = 0.001). It matches the base model's thinking-on score at a fraction of the cost.
- **Plain trace distillation did not help.** Training on the 27B's traces (A2: 52.8%) or on the 4B's own traces
  (A3: 48.4%) left thinking-on accuracy where it was, even on v2 dev, which has the same distribution as the
  training data.
- **Why it did not help:** the base 4B gets TreeBench perspective questions wrong *systematically*. It picks the
  opposite left/right side 73% of the time (16% correct, below the 25% guess rate). The 27B teacher has the same
  flip without tools. Keeping only correct teacher traces therefore throws away almost every perspective
  question (21 of 263 kept), and 84% of what remains are questions the 4B already answers correctly.
- **Traces written from the stored geometry fix the flip** (TreeBench perspective 16% → 42–47%, opposite side
  73% → 30–32%). On their own they are short, and the model learned to think in ~180 tokens on every question,
  which cost accuracy elsewhere. Mixed into the long 27B traces they kept the fix without the collapse.
- **A2's thinking-off answers used as thinking traces** (583 examples) left thinking-on accuracy unchanged
  (51.1%) but raised thinking-off accuracy to 48.1% on TreeBench (p = 0.014) and 61.8% on v2 dev (p = 0.001),
  although the arm contains thinking-on examples only ([section 8](#8-step-6-a2s-thinking-off-answers-as-thinking-traces)).

## Contents

1. [Setup](#1-setup)
2. [Data v2](#2-data-v2)
3. [Step 1: teacher and self traces](#3-step-1-teacher-and-self-traces)
4. [Step 2: Tanvir's three arms on data v2](#4-step-2-tanvirs-three-arms-on-data-v2)
5. [Step 3: why the trace arms did not help](#5-step-3-why-the-trace-arms-did-not-help)
6. [Step 4: traces written from our own geometry](#6-step-4-traces-written-from-our-own-geometry)
7. [Step 5: A2 traces + geometry perspective traces](#7-step-5-a2-traces--geometry-perspective-traces)
8. [Step 6: A2's thinking-off answers as thinking traces](#8-step-6-a2s-thinking-off-answers-as-thinking-traces)
9. [Full result tables](#9-full-result-tables)
10. [Comparison with Tanvir's data v1 arms](#10-comparison-with-tanvirs-data-v1-arms)
11. [Engineering notes](#11-engineering-notes)
12. [Open questions and next steps](#12-open-questions-and-next-steps)
13. [Files, runs and how to reproduce](#13-files-runs-and-how-to-reproduce)

## 1. Setup

**Goal.** Improve Qwen3.5-4B on TreeBench (405 multiple-choice questions on dense photos; 10 categories) by
supervised fine-tuning on our own TreeBench-style training data, following Tanvir's procedure from data v1.

**Evaluation.** Every model is evaluated on:

- **TreeBench**, 405 questions. Category sizes: perspective 85, OCR 68, ordering 57, comparison 44, contact and
  occlusion 41, attributes 29, spatial containment 29, physical state 23, object retrieval 16, material 13. A
  single question in a small category moves its percentage by 3–8 points.
- **v2 dev**, 275 held-out questions from data v2 (photos never used in training): perspective 129, comparison
  70, ordering 51, OCR 25.

Both are run in two modes, with the sampling Qwen recommends for each:

| Mode | temperature | top_p | top_k | presence penalty | max tokens |
|---|---|---|---|---|---|
| Thinking on | 1.0 | 0.95 | 20 | 1.5 | 25,000 |
| Thinking off | 0.7 | 0.8 | 20 | 1.5 | 25,000 |

One sampled answer per question, seed 0, client timeout 3,600 s. "vs base" compares each model with the base
model question by question (questions it fixed / questions it broke), with an exact McNemar test. With 405
questions a difference of 2–3 points is within noise.

**Hardware.** The H100 node was fully held by 7-day jobs, so everything ran on the Quadro RTX 8000 nodes (48 GB,
Turing, no bf16): training and serving in float16. To keep comparisons fair, the base model was re-evaluated in
float16 on the same GPUs. Its scores (51.4% thinking on, 42.5% off) match Tanvir's bf16 H100 runs (52.3% and
42.7%), so the number format does not explain any difference below.

**Training recipe** (Tanvir's, unchanged except for float16): LoRA r 64, α 128, dropout 0.05 on the language
model only; learning rate 1e-4, cosine, 3% warmup; effective batch 32 (micro-batch 1); 2 epochs; examples
longer than 15,000 tokens dropped (none were); loss on the target only; the adapter is merged and the
multi-token-prediction weights (`mtp.*`) are copied back so vLLM can serve the merged model.

## 2. Data v2

Built to fix data v1's weaknesses (details in the data v2 doc tab and commit `da7ac6b`). Each split uses its own
photos:

| Split | Questions | Photos | Generated perspective | MultihopSpatial | Ordering | Comparison | OCR copies |
|---|---|---|---|---|---|---|---|
| SFT | 2,570 | 1,952 | 263 | 1,000 | 486 | 588 | 233 |
| RL | 2,559 | 1,947 | 264 | 1,000 | 503 | 560 | 232 |
| dev | 275 | 216 | 29 | 100 | 51 | 70 | 25 |

- **Generated questions** come from SA-1B photos: objects detected, depth estimated, people's facing estimated
  from pose. Perspective labels use the person's facing and both objects' 3D positions; ordering and comparison
  use depth.
- **MultihopSpatial** questions are human-labelled (1-, 2- and 3-hop perspective questions). They carry no
  geometry.
- **Two problems found in review and fixed before training:**
  - OCR copies first put the question in a banner above the photo. TreeBench writes it in white text directly
    on the photo. The copies were re-rendered to match TreeBench's format, measured from its 68 OCR images.
  - Questions named objects with position hints ("the woman … on the right side of the image"), which tells the
    model where to look. All hints were removed. Every description was re-checked without the position:
    Qwen3.5-9B must find the right object from the description alone. 6,527 of 7,354 passed.
- **Why 2,570 and not more.** The generator asked for about 3,700 SFT questions, but the pool ran out:
  - Perspective needs a person whose facing is clear plus a second object well apart from them. Only 1,311 such
    candidates came out of 33,558 photos, across all splits.
  - The leftover pool is empty for both SFT and RL.

## 3. Step 1: teacher and self traces

Thinking-on answers to all 2,570 SFT questions from Qwen3.5-27B (teacher) and Qwen3.5-4B (self), with Tanvir's
settings (temperature 1.0, top_p 0.95, top_k 20, presence penalty 1.5, max 8,192 tokens). The 27B ran on two
Quadros with tensor parallelism (12 h 11 min); the 4B on one (7 h 37 min). No request errors.

A trace is **usable** if the answer is correct, the thinking finished, and it has at most 4,096 thinking tokens.

| | 27B correct | 27B usable | 4B correct | 4B usable |
|---|---|---|---|---|
| All (2,570) | 67% | 1,466 (57%) | 57% | 1,230 (48%) |
| Perspective (1,263) | 54% | 537 (43%) | 40% | 369 (29%) |
| Ordering (486) | 63% | 245 (50%) | 56% | 216 (44%) |
| OCR (233) | 67% | 132 (57%) | 58% | 110 (47%) |
| Comparison (588) | 96% | 552 (94%) | 94% | 535 (91%) |

Comparison questions are nearly always answered correctly, so they make up a large share of the usable traces.

## 4. Step 2: Tanvir's three arms on data v2

Arms built with `training/make_sft_arms.py` (the same filter as above, plus traces mentioning "ground truth"
dropped):

| Arm | Training target | Examples | Thinking during training | Training time | Loss (first → last step) |
|---|---|---|---|---|---|
| A1 bare answers | the letter only | 1,463 (same questions as A2) | off | 3.2 h | 2.29 → 0.04 |
| A2 27B traces | 27B thinking + letter | 1,463 | on | 5.1 h | 0.44 → 0.33 |
| A3 4B self traces | 4B's own thinking + letter | 1,221 | on | 5.1 h | 0.41 → 0.31 |

A2's mix: comparison 552 (38%), perspective 535 (514 MultihopSpatial + 21 generated), ordering 244, OCR 132.

**Results** (full tables in [section 9](#9-full-result-tables)):

| | TreeBench, thinking on | TreeBench, thinking off | v2 dev, thinking on | v2 dev, thinking off |
|---|---|---|---|---|
| Base | 51.4% | 42.5% | 66.5% | 52.0% |
| A1 bare answers | — | **51.4%** (p = 0.001) | — | **79.6%** (p < 0.001) |
| A2 27B traces | 52.8% (p = 0.53) | 44.0% (p = 0.52) | 66.9% (p = 1.0) | 54.9% (p = 0.22) |
| A3 4B self traces | 48.4% (p = 0.18) | 43.5% (p = 0.66) | 65.8% (p = 0.88) | 51.3% (p = 0.84) |

- **A1 works with thinking off.** It rises 8.9 points on TreeBench, most of all on perspective (13% → 38%). Its
  answer letters follow the gold distribution, so it is not favouring one letter.
- **A1 with thinking on is not meaningful.** It was trained only on thinking-off examples. With thinking on it
  writes one letter and stops without closing the think block, so the answer field is empty and the run grades
  as 0%. Counting that letter gives 51.1%, the same as thinking off. It is left out of the thinking-on tables.
- **A2 and A3 are level with the base model** in both modes, even on v2 dev. The traces mainly made thinking
  shorter: median 2,610 → 2,213 (A2) and 1,983 (A3) tokens on TreeBench.

## 5. Step 3: why the trace arms did not help

We first checked whether the problem was the training code or the data, then measured what the traces teach.

**1. The training loop is correct.** Decoding a real A2 example shows the prompt ends exactly as vLLM's
thinking-on prompt does (`<|im_start|>assistant\n<think>\n`), with the loss only on the thinking text, the
closing `</think>` and the letter. A1, trained by the same code, gained 9–28 points, so the loop and the merge
work.

**2. The base model's main error is a systematic left/right flip.** On TreeBench perspective questions with a
left/right answer:

| Model | Perspective correct | Opposite side picked |
|---|---|---|
| Base 4B, thinking on | 16% | 73% |
| Base 4B, thinking off | 13% | 79% |
| 27B, thinking on, no tools (Tanvir's H100 run) | 25% | 65% |
| 27B, thinking off, no tools | 13% | 85% |
| 27B, thinking on, with tools (`tb3`) | 59% | 26% |
| 27B, thinking off, with tools | 55% | 26% |

Without tools the 27B has the same flip. Its overall lead over the 4B (57.8% vs 51.4%) comes from other
categories (ordering 53% vs 37%, OCR, contact, spatial), not perspective. With tools it fixes the flip
(TreeBench 64.2% thinking on, 63.2% off).

The same pattern holds on our generated perspective questions, where the models score below chance in the same
direction:

| | Overall accuracy | Same quadrant | Left/right flipped | Front/back flipped | Both flipped |
|---|---|---|---|---|---|
| 27B (158 classified answers) | 14% | 28% | 42% | 15% | 15% |
| 4B (201 classified answers) | 6% | 10% | 55% | 6% | 29% |

The last four columns are shares of the answers that could be classified (finished, with a parsable quadrant
option), so "same quadrant" is higher than the overall accuracy. Being below chance in the same direction on
TreeBench and on our data indicates that our labels follow TreeBench's convention and the models get that
convention wrong.

**3. Keeping only correct traces drops the questions that matter.** Of the 263 generated perspective questions,
A2 kept 21 and A3 even fewer. The few kept are likely right by chance: the 27B scores below the guess rate
on them.

**4. Most of what the trace arms train on, the 4B already knows.** 84% of A2's 1,463 questions are ones the 4B
already answered correctly (comparison: 3% new; ordering: 15% new; MultihopSpatial perspective: 31% new). A3 by
construction contains only questions the 4B got right once.

**5. Some "correct" traces are lucky guesses.** Taking accuracy = skill + (1 − skill) × guess rate, the
estimated share of correct answers that are guesses is 18% (27B, MultihopSpatial perspective) to 35% (4B, same
questions), and 24–33% on ordering. Those traces reach the right letter through wrong reasoning.

**6. A1 works because its whole loss is on the answer.** In A2 the letter is about 1 token out of ~2,000; in
A1 it is the only token. The 514 MultihopSpatial perspective questions alone moved A1 from mostly flipped (21%
same side) to mostly right (55% same side).

**Label spot check.** On one generated question where the 27B and our label disagree, the 27B's left/right
geometry was right, but it judged the second person to be nearer the wall, while our depth model places her
slightly nearer the camera. Our label ("Left rear") is defensible but borderline (she is almost directly behind
him). One example does not establish an error rate; a hand check of 30–50 generated perspective questions would.

## 6. Step 4: traces written from our own geometry

**Idea.** Write a correct, step-by-step trace for every generated question from the geometry that produced its
label, so the training mix is no longer limited to what a teacher happens to get right
(`training/data_v2/geometry_traces.py`). Each trace is checked to reach the stored answer; all 1,570 generated SFT
questions got one (MultihopSpatial has no geometry, so no trace). Median length about 680 characters (~170
tokens). A perspective trace:

1. finds both objects in the photo ("upper right", "lower left");
2. says which way the person faces and what that means: "they face the camera, so their right hand is on the
   image's left", or "turned toward the image's left, so their right side points away from the camera";
3. says where the target is in the image (left/right of them, nearer/farther from the camera);
4. converts that into the person's own frame, which gives the answer.

Ordering and comparison traces state the objects' positions and the depth order. A first version of the
"closer to person" trace contradicted itself (it described each offset on its own scale); it now compares the
two objects' sideways and depth gaps directly and is checked against the true 3D distances.

**Hard cases.** The 4B (self run) got wrong: perspective 94%, ordering 43–56%, closer-to-person 24%,
closer-to-camera 4%. So "closer to camera" was cut to the 28 the 4B got wrong plus 120 it got right.

| Arm | Contents | Examples | Training time | Loss |
|---|---|---|---|---|
| G | geometry traces: all perspective (307 incl. OCR copies), ordering (581), closer-to-person (67), closer-to-camera (148) | 1,103 | 3.6 h | 1.52 → 0.03 |
| G+MHS | G plus A2's 514 MultihopSpatial 27B traces | 1,617 | 4.7 h | 1.19 → 0.14 |

**Results:**

| | TreeBench, thinking on | Perspective | Opposite side | Median thinking | v2 dev, thinking on |
|---|---|---|---|---|---|
| Base | 51.4% | 16% | 73% | 2,610 | 66.5% |
| G | 47.9% (p = 0.26) | **42%** | **32%** | 178 | 58.5% (p = 0.02, worse) |
| G+MHS | 48.1% (p = 0.26) | 35% | 34% | 201 | **72.4%** (p = 0.05) |

- **The flip is fixed**: the first thinking-on arms to move it.
- **Thinking collapsed to ~180–200 tokens on every question type**, and the categories that need careful
  looking dropped (G vs base: attributes 66 → 45%, OCR 82 → 66%, object retrieval 75 → 56%, spatial 79 → 55%).
  About 1,100 short traces were enough to retrain the model's thinking length everywhere.
- **Ordering got worse** (37 → 28%). The ordering traces only assert the depth order ("from nearest to farthest:
  the third, then the fifth…") without a reason, so the model learned to assert.
- **G alone is worse on v2 dev**, whose perspective questions are mostly MultihopSpatial; G has none of those.
- **Thinking-off results for these arms are partly format failures.** With thinking off, G writes its
  template reasoning in the visible answer and often ends with "… the laptop (C)." The letter extractor does not
  read that, so 82 of 405 TreeBench answers (G) and 44 (G+MHS) have no letter and grade as wrong.

## 7. Step 5: A2 traces + geometry perspective traces

**Idea.** Keep A2's long 27B traces, so the model keeps thinking carefully, and swap only the perspective
traces: the 26 generated perspective traces from the 27B are replaced by the 307 geometry perspective traces
(263 photo questions + 44 OCR copies). 1,744 examples; 5.9 h; loss 0.56 → 0.30.

| | TreeBench, thinking on | vs base | Perspective | Opposite side | Median thinking | v2 dev, thinking on |
|---|---|---|---|---|---|---|
| Base | 51.4% | — | 16% | 73% | 2,610 | 66.5% |
| A2 | 52.8% | +34 / −28, p = 0.53 | 21% | 68% | 2,213 | 66.9% |
| G | 47.9% | +60 / −74, p = 0.26 | 42% | 32% | 178 | 58.5% |
| **A2 + geometry perspective** | **57.5%** | **+63 / −38, p = 0.017** | **47%** | **30%** | 1,180 | **72.7%** (p = 0.03) |
| 27B, no tools (reference) | 57.8% | | 25% | 65% | | |

By TreeBench category (thinking on):

| | Base | A2 | G | A2 + geo |
|---|---|---|---|---|
| Perspective (85) | 16% | 21% | 42% | **47%** |
| Contact and occlusion (41) | 51% | 51% | 44% | **61%** |
| Physical state (23) | 61% | 61% | 65% | **74%** |
| Spatial containment (29) | 79% | 76% | 55% | 79% |
| Object retrieval (16) | 75% | 88% | 56% | 75% |
| OCR (68) | 82% | 78% | 66% | 76% |
| Comparison (44) | 45% | 52% | 43% | 50% |
| Ordering (57) | 37% | 42% | 28% | 35% |
| Attributes (29) | 66% | 59% | 45% | **52%** |
| Material (13) | 62% | 62% | 54% | 54% |

- The mix keeps the flip fix and keeps thinking long enough (median 1,180 tokens) to avoid G's losses.
- Attributes still drop (66 → 52%), and OCR and material a little; shorter thinking is the likely cause.
- Thinking off does not improve (44.2%); the arm contains thinking-on examples only.
- One training seed. p = 0.017 makes chance unlikely, but a second seed would confirm it.

## 8. Step 6: A2's thinking-off answers as thinking traces

**Idea.** With thinking off, the fine-tuned A2 often writes short, committed visual reasoning in its visible
answer ("Look at each option: … so the answer is B"), unlike the long, hedging thinking-on traces. Use those
answers as the thinking:

1. A2 answers all 2,570 SFT questions with thinking off (TreeBench thinking-off sampling, max 8,192 tokens).
2. Keep answers that are correct, finished, at least 30 words (so bare letters are dropped) and at most 4,096
   tokens.
3. Each example becomes `<think>{A2's visible answer}</think>` followed by the letter.
4. Train the base 4B on them (same recipe), then evaluate on TreeBench and v2 dev, both modes.

Choices made: teacher A2; all 2,570 SFT questions (A2 trained on 1,463 of them, so some answers may be
recalled rather than reasoned); no geometry perspective traces, to test the idea on its own.

**Arm** (`training/data_v2/make_nothink_trace_arm.py`). Of A2's 2,570 thinking-off answers, 1,093 were wrong,
891 had under 30 words, 3 were too long, and **583 were kept**: perspective 283, ordering 189, comparison 82,
OCR 29. Median 191 words. Generation 1.3 h, training 1.4 h (loss 0.30 on average).

**Results:**

| | TreeBench, thinking on | TreeBench, thinking off | v2 dev, thinking on | v2 dev, thinking off |
|---|---|---|---|---|
| Base | 51.4% | 42.5% | 66.5% | 52.0% |
| A1 bare answers | — | 51.4% (p = 0.001) | — | 79.6% (p < 0.001) |
| A2 27B traces | 52.8% (p = 0.53) | 44.0% (p = 0.52) | 66.9% (p = 1.0) | 54.9% (p = 0.22) |
| A2 + geometry perspective | 57.5% (p = 0.017) | 44.2% (p = 0.49) | 72.7% (p = 0.03) | 54.2% (p = 0.48) |
| **A2 thinking-off traces** | 51.1% (+35 / −36, p = 1.0) | **48.1%** (+52 / −29, **p = 0.014**) | 64.4% (p = 0.43) | **61.8%** (+45 / −18, **p = 0.001**) |

- **Thinking on: no gain.** Median thinking dropped to 221 tokens, as with the other short-trace arm (G).
  Perspective stays flipped (21%, opposite side 68%): the kept perspective answers are mostly MultihopSpatial (244 of 283),
  and A2 itself has the flip.
- **Thinking off: a significant gain**, although the arm has no thinking-off examples. Likely reason: the
  model now writes visible reasoning more often when thinking is off. Short or letter-only answers fell from
  84 of 405 (base) and 89 (A2) to 43. Its TreeBench gains are on attributes (38 → 59%), comparison (43 → 55%),
  contact (37 → 49%) and OCR (65 → 71%); on v2 dev OCR rose from 32% to 80%.
- It is still below A1 with thinking off (51.4% TreeBench, 79.6% dev), which trained on 1,463 bare answers.

## 9. Full result tables

Generated by `analysis/sft_v2_compare.py`. "No letter" counts answers with no extractable option letter (graded
wrong). "Opposite side" is the share of TreeBench perspective answers on the other left/right side from the
gold answer.

#### TreeBench (405), thinking on

| Model | Accuracy | vs base (+fixed / −broken) | McNemar p | Median thinking tokens | No letter | Opposite side | Attributes | Material | OCR | Object Retrieval | Physical State | Comparison | Contact and Occlusion | Ordering | Perspective Transform | Spatial Containment |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base Qwen3.5-4B | **51.4%** | — | — | 2,610 | 1 | 73% | 66% | 62% | 82% | 75% | 61% | 45% | 51% | 37% | 16% | 79% |
| A2 27B traces | **52.8%** | +34 / −28 | 0.526 | 2,213 | 1 | 68% | 59% | 62% | 78% | 88% | 61% | 52% | 51% | 42% | 21% | 76% |
| A3 4B self traces | **48.4%** | +27 / −39 | 0.175 | 1,983 | 1 | 76% | 62% | 54% | 79% | 81% | 65% | 36% | 49% | 30% | 15% | 79% |
| G geometry traces | **47.9%** | +60 / −74 | 0.261 | 178 | 7 | 32% | 45% | 54% | 66% | 56% | 65% | 43% | 44% | 28% | 42% | 55% |
| G+MHS | **48.1%** | +51 / −64 | 0.263 | 201 | 1 | 34% | 52% | 54% | 74% | 69% | 57% | 36% | 41% | 32% | 35% | 62% |
| A2 + geometry perspective | **57.5%** | +63 / −38 | 0.017 | 1,180 | 1 | 30% | 52% | 54% | 76% | 75% | 74% | 50% | 61% | 35% | 47% | 79% |
| A2 thinking-off traces | **51.1%** | +35 / −36 | 1.000 | 221 | 0 | 68% | 66% | 69% | 72% | 81% | 65% | 55% | 49% | 32% | 21% | 76% |

#### TreeBench (405), thinking off

| Model | Accuracy | vs base (+fixed / −broken) | McNemar p | Median thinking tokens | No letter | Opposite side | Attributes | Material | OCR | Object Retrieval | Physical State | Comparison | Contact and Occlusion | Ordering | Perspective Transform | Spatial Containment |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base Qwen3.5-4B | **42.5%** | — | — | 0 | 1 | 79% | 38% | 54% | 65% | 75% | 57% | 43% | 37% | 37% | 13% | 66% |
| A1 bare answers | **51.4%** | +76 / −40 | 0.001 | 0 | 0 | 45% | 59% | 38% | 63% | 69% | 61% | 57% | 49% | 33% | 38% | 76% |
| A2 27B traces | **44.0%** | +33 / −27 | 0.519 | 0 | 0 | 73% | 41% | 54% | 66% | 69% | 65% | 45% | 39% | 33% | 19% | 59% |
| A3 4B self traces | **43.5%** | +25 / −21 | 0.659 | 0 | 0 | 79% | 52% | 54% | 65% | 75% | 61% | 52% | 39% | 26% | 13% | 66% |
| G geometry traces | **40.5%** | +63 / −71 | 0.546 | 0 | 82 | 27% | 55% | 54% | 43% | 75% | 52% | 41% | 37% | 19% | 32% | 59% |
| G+MHS | **44.0%** | +52 / −46 | 0.614 | 0 | 44 | 46% | 41% | 54% | 54% | 81% | 61% | 45% | 41% | 33% | 26% | 59% |
| A2 + geometry perspective | **44.2%** | +42 / −35 | 0.494 | 0 | 12 | 53% | 45% | 38% | 56% | 69% | 65% | 43% | 44% | 35% | 25% | 66% |
| A2 thinking-off traces | **48.1%** | +52 / −29 | 0.014 | 0 | 1 | 74% | 59% | 54% | 71% | 69% | 65% | 55% | 49% | 33% | 18% | 66% |

#### v2 dev (275), thinking on

| Model | Accuracy | vs base (+fixed / −broken) | McNemar p | Median thinking tokens | No letter | OCR | Comparison | Ordering | Perspective Transform |
|---|---|---|---|---|---|---|---|---|---|
| Base Qwen3.5-4B | **66.5%** | — | — | 2,521 | 1 | 64% | 99% | 71% | 48% |
| A2 27B traces | **66.9%** | +23 / −22 | 1.000 | 2,031 | 0 | 64% | 99% | 59% | 53% |
| A3 4B self traces | **65.8%** | +21 / −23 | 0.880 | 1,958 | 0 | 68% | 97% | 67% | 48% |
| G geometry traces | **58.5%** | +28 / −50 | 0.017 | 163 | 1 | 64% | 99% | 65% | 33% |
| G+MHS | **72.4%** | +38 / −22 | 0.052 | 198 | 0 | 64% | 97% | 71% | 61% |
| A2 + geometry perspective | **72.7%** | +36 / −19 | 0.030 | 1,334 | 1 | 68% | 99% | 69% | 61% |
| A2 thinking-off traces | **64.4%** | +17 / −23 | 0.430 | 202 | 0 | 76% | 97% | 53% | 49% |

#### v2 dev (275), thinking off

| Model | Accuracy | vs base (+fixed / −broken) | McNemar p | Median thinking tokens | No letter | OCR | Comparison | Ordering | Perspective Transform |
|---|---|---|---|---|---|---|---|---|---|
| Base Qwen3.5-4B | **52.0%** | — | — | 0 | 1 | 32% | 93% | 59% | 31% |
| A1 bare answers | **79.6%** | +86 / −10 | 0.000 | 0 | 0 | 60% | 100% | 75% | 74% |
| A2 27B traces | **54.9%** | +20 / −12 | 0.215 | 0 | 0 | 36% | 96% | 53% | 37% |
| A3 4B self traces | **51.3%** | +11 / −13 | 0.839 | 0 | 0 | 32% | 94% | 53% | 31% |
| G geometry traces | **36.4%** | +21 / −64 | 0.000 | 0 | 129 | 0% | 97% | 12% | 20% |
| G+MHS | **49.1%** | +29 / −37 | 0.389 | 0 | 46 | 24% | 90% | 41% | 35% |
| A2 + geometry perspective | **54.2%** | +28 / −22 | 0.480 | 0 | 3 | 24% | 99% | 45% | 40% |
| A2 thinking-off traces | **61.8%** | +45 / −18 | 0.001 | 0 | 5 | 80% | 90% | 51% | 47% |

G's thinking-off rows are dominated by unparsed answers (see section 6), so they understate the model.

## 10. Comparison with Tanvir's data v1 arms

Same recipe, data v1, bf16 on the H100:

| | TreeBench thinking on, v1 | v2 | TreeBench thinking off, v1 | v2 |
|---|---|---|---|---|
| Base | 52.3% | 51.4% | 42.7% | 42.5% |
| A1 bare answers | — | — | 46.4% | **51.4%** |
| A2 27B traces | 51.6% | 52.8% | **48.6%** (p = 0.006) | 44.0% |
| A3 4B self traces | 51.9% | 48.4% | 44.4% | 43.5% |
| A2 + geometry perspective | — | **57.5%** | — | 44.2% |
| A2 thinking-off traces | — | 51.1% | — | 48.1% |

On v1 the best arm was A2 with thinking off. On v2, A1 is the best thinking-off arm and A2 has no effect; with
geometry perspective traces added, A2 becomes the best thinking-on model.

## 11. Engineering notes

- **Training in float16 on Turing.** Tanvir's environment is a CUDA 13 build that fails on the Quadros'
  driver (CUDA 12.8). A CUDA 12.9 environment was built (`~/venvs/train-qwen35-cu12`). `training/sft.py` gained:
  - `--dtype fp16`: base weights in fp16, LoRA weights in fp32, fp16 mixed precision with loss scaling.
  - A patch that stops transformers passing `enable_gqa` to PyTorch's attention. Without it, PyTorch falls back
    to the plain math kernel on Turing, which builds a full fp32 attention matrix and ran out of memory on
    15,000-token examples.
  - A chunked cross-entropy loss (2,048 positions at a time). Computing the full logits at once needed 13.5 GB.

  With these, a 14,600-token example trains in about 19 s with peak memory 22.7 GB.
- **No packing, one example per micro-batch.** Qwen3.5's linear-attention layers would carry state across
  packed examples without the right kernels.
- **Serving** used the CUDA 12.9 vLLM build (`~/venvs/vllm-cu129`) in float16.
- **Problems hit:**
  - **Timeouts.** The first base TreeBench run (thinking on) lost 19 answers to a 600 s client timeout (49.4%).
    It was rerun with 3,600 s, giving 51.4%.
  - **Compile-cache clash.** Two vLLM servers loading the same model at once collided in the shared compile
    cache on NFS ("stale file handle"). Each job now uses its own cache on the node's local disk
    (`VLLM_CACHE_ROOT`).
  - **Scheduling conflict.** `slurm/treebench_qwen35_4b.sh` pins `--nodelist=h100`, which conflicts with
    `--exclude=h100`. Quadro jobs override the node list.
- **Disk.** The 27B weights (52 GB) are in the user's Hugging Face cache. Merged 4B checkpoints are about 9 GB
  each, in `/home/bhsshah/vlm-project/checkpoints/sft_v2/` (not in git).

## 12. Open questions and next steps

1. **Second seed for A2 + geometry perspective**, to confirm the +6 points.
2. **Ordering traces that argue from geometry**, as the perspective ones do (which object is lower in the frame,
   larger, in front of another), instead of asserting the depth order. Ordering is the one category no arm has
   improved.
3. **Longer, more natural geometry traces**, for example by giving the 27B the geometry facts and asking it to
   write the reasoning in its own style. That may remove the attribute and OCR losses from shorter thinking.
4. **One model good in both modes**: add A1-style thinking-off examples to the best thinking-on arm.
5. **Hand check of 30–50 generated perspective labels**, especially near the 30° margin.
6. **RL on the RL split** (2,559 questions, not yet used), with a correctness reward.
7. **Letter extraction** could accept answers ending "… (C)." That would not change thinking-on results (at most
   7 unparsed answers per run) but would make G's thinking-off numbers comparable.

## 13. Files, runs and how to reproduce

**Code** (this branch):

| File | What it does |
|---|---|
| `training/data_v2/` (`generate.py`, `labels.py`, `verify_descriptions.py`, …) | data v2 pipeline (commit `da7ac6b`) |
| `training/make_sft_arms.py` | A1/A2/A3 from the trace runs (Tanvir's) |
| `training/data_v2/geometry_traces.py` | thinking traces written from the stored geometry |
| `training/data_v2/make_geometry_arms.py` | G, G+MHS and A2 + geometry perspective arms |
| `training/data_v2/make_nothink_trace_arm.py` | arm from a model's thinking-off answers (step 6) |
| `training/sft.py` | LoRA SFT; `--dtype fp16`, attention patch, chunked loss |
| `slurm/sft_v2_arm.sh` | train + merge one arm on a Quadro |
| `slurm/eval_v2.sh` | serve one model and run v2 dev / TreeBench / SFT questions in one mode |
| `slurm/treebench_qwen35_4b.sh` | serve + one run (used for the trace runs and base evaluations) |
| `configs/train_v2/` | trace-run, dev, SFT-question and TreeBench configs |
| `analysis/sft_v2_compare.py` | every table in section 9 |

**Runs** (`runs/`, added with Git LFS):

- Trace runs: `train_v2__teacher-27b-think__sft`, `train_v2__self-4b-think__sft`.
- Base: `train_v2__base-4b-{think,nothink}__dev`, `treebench__base-4b__think-fp16`,
  `treebench__vllm__Qwen_Qwen3.5-4B__default__nothink-fp16`.
- Arms: `train_v2__sft-<arm>-{think,nothink}__dev` and `treebench__sft-<arm>__{think,nothink}-fp16` for
  `<arm>` in `a1_bare, a2_teacher, a3_self, g_hard, g_hard_mhs, a2_geo_persp, a2_nothink_traces`.
- A2 thinking-off answers on the SFT questions: `train_v2__sft-a2_teacher-nothink__sft`.
- 27B TreeBench runs (Tanvir's): `/home/marafat/vlm-project/runs/treebench__vllm__Qwen_Qwen3.5-27B__default__*`.

**Data and checkpoints** (not in git): `/home/bhsshah/vlm-project/data/train_v2/` (questions, images),
`/home/bhsshah/vlm-project/data/sft_arms_v2/` (arm files), `/home/bhsshah/vlm-project/checkpoints/sft_v2/`
(adapters and merged models).

**Commands:**

```bash
# traces (27B on two Quadros)
VLLM_ENV=$HOME/venvs/vllm-cu129 DTYPE=float16 TP=2 MODEL=Qwen/Qwen3.5-27B \
  CONFIG=configs/train_v2/teacher-27b-think-sft.yaml \
  sbatch --nodelist=quadro2 --gres=gpu:2 slurm/treebench_qwen35_4b.sh
# arms
python training/make_sft_arms.py --data-dir data/train_v2/sft --teacher-run runs/train_v2__teacher-27b-think__sft \
  --self-run runs/train_v2__self-4b-think__sft --out data/sft_arms_v2
python training/data_v2/geometry_traces.py --split-dir data/train_v2/sft \
  --labels 'data/train_v2/annotations/labels_*.jsonl' --out data/sft_arms_v2/geometry.jsonl
python training/data_v2/make_geometry_arms.py --questions data/train_v2/sft/questions.jsonl \
  --geometry data/sft_arms_v2/geometry.jsonl --self-run runs/train_v2__self-4b-think__sft \
  --a2 data/sft_arms_v2/a2_teacher.jsonl --out data/sft_arms_v2
# train one arm, then evaluate it (one job per mode)
ARM=a2_geo_persp sbatch --nodelist=quadro2 slurm/sft_v2_arm.sh
MODEL=checkpoints/sft_v2/a2_geo_persp/merged NAME=sft-a2_geo_persp MODE=think \
  VLLM_CACHE_ROOT=/tmp/$USER-vllm-cache-a2geo sbatch --nodelist=quadro2 slurm/eval_v2.sh
# tables
PYTHONPATH=src python analysis/sft_v2_compare.py
```
