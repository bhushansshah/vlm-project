# TreeBench: A vs B on 405 shared questions

- **A** = `treebench__vllm__Qwen_Qwen3.5-27B__default__think-h100`
- **B** = `treebench__vllm__Qwen_Qwen3.5-27B__default__agent-tools-tb3-native-sys__think-h100`

## Accuracy and paired outcomes

| Questions | n | A | B | both right | only A | only B | neither | McNemar p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 405 | 57.8% | 64.2% | 192 | 42 | 68 | 103 | 0.0167 |
| Perception | 149 | 73.8% | 81.2% | 105 | 5 | 16 | 23 | 0.0266 |
| Reasoning | 256 | 48.4% | 54.3% | 87 | 37 | 52 | 80 | 0.1374 |
| Perception/Attributes | 29 | 58.6% | 75.9% | 16 | 1 | 6 | 6 | 0.125 |
| Perception/Material | 13 | 61.5% | 69.2% | 8 | 0 | 1 | 4 | 1.0 |
| Perception/OCR | 68 | 86.8% | 86.8% | 56 | 3 | 3 | 6 | 1.0 |
| Perception/Object Retrieval | 16 | 75.0% | 93.8% | 12 | 0 | 3 | 1 | 0.25 |
| Perception/Physical State | 23 | 60.9% | 69.6% | 13 | 1 | 3 | 6 | 0.625 |
| Reasoning/Comparison | 44 | 52.3% | 43.2% | 14 | 9 | 5 | 16 | 0.424 |
| Reasoning/Contact and Occlusion | 41 | 61.0% | 53.7% | 20 | 5 | 2 | 14 | 0.4531 |
| Reasoning/Ordering | 57 | 52.6% | 36.8% | 15 | 15 | 6 | 21 | 0.0784 |
| Reasoning/Perspective Transform | 85 | 24.7% | 58.8% | 13 | 8 | 37 | 27 | 0.0 |
| Reasoning/Spatial Containment | 29 | 86.2% | 93.1% | 25 | 0 | 2 | 2 | 0.5 |

## How the misses break down

| Outcome | A | B |
| --- | --- | --- |
| correct | 234 | 260 |
| cut off | 5 | 0 |
| no letter | 0 | 1 |
| wrong letter | 166 | 144 |

## Perspective (four-direction options): left/right scored separately

| | A | B |
| --- | --- | --- |
| questions | 74 | 75 |
| whole answer right | 20 (27.0%) | 46 (61.3%) |
| front/back right | 51 (68.9%) | 63 (84.0%) |
| left/right right | 26 (35.1%) | 54 (72.0%) |
| right if left/right mirrored | 31 (41.9%) | 17 (22.7%) |

## Thinking length and latency (medians)

| Run | answers | n | output tokens | thinking tokens | latency (s) |
| --- | --- | --- | --- | --- | --- |
| A | correct | 234 | 1342.5 | 1338.5 | 35 |
| A | wrong | 171 | 3907 | 3809 | 121 |
| B | correct | 260 | 969.5 | 694.5 | 35 |
| B | wrong | 145 | 1466 | 1049 | 60 |

## Grounding: boxes in the thinking that match both target boxes (IoU ≥ 0.3)

| Group | A: cites boxes | A: targets found | B: cites boxes | B: targets found |
| --- | --- | --- | --- | --- |
| perspective / correct | 11/21 | 10/11 | 0/50 | 0/0 |
| perspective / wrong | 45/64 | 34/45 | 0/35 | 0/0 |
| other / correct | 99/213 | 73/99 | 0/210 | 0/0 |
| other / wrong | 66/107 | 43/66 | 0/110 | 0/0 |

## Distillation yield: 68 questions where B is right and A is wrong

- Reasoning/Perspective Transform: 37
- Reasoning/Ordering: 6
- Perception/Attributes: 6
- Reasoning/Comparison: 5
- Perception/OCR: 3
- Perception/Physical State: 3
- Perception/Object Retrieval: 3
- Reasoning/Contact and Occlusion: 2
- Reasoning/Spatial Containment: 2
- Perception/Material: 1

### tb000 (Reasoning/Perspective Transform): gold C, A D, B C

> From the perspective of the building with the text "Camara Municipal", in which direction is the road sign with the text "Titan" to the entrance of the building?

**A, end of thinking:**

```
t" is an option.
    *   In a grid based system (Top-Left, Top-Right, Bottom-Left, Bottom-Right), "Front Left" corresponds to Bottom-Left.
    *   The sign is in the Bottom-Left quadrant relative to the building?
    *   Building center ~ (300, 600).
    *   Sign center ~ (200, 750).
    *   Sign is Lower (higher y) and Left (lower x).
    *   Lower = Front (in 3D projection).
    *   Left = Left.
    *   So "Front Left" is the correct 2D/3D correspondence.
    *   So D is the technical answer.

    *   One caveat: What if "To the left" is the intended answer because the sign is strictly to the left side of the building's footprint?
    *   But it's clearly in front.
    *   I'll go with D.
```

**B, end of thinking:**

```

```
