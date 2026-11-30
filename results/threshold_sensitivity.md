# Sensitivity to the thresholds (complete test sets, 15,485 problems)

Recomputed from the saved results, without running the models again
(`python scripts/threshold_sensitivity.py`). Values used: theta = 0.3, rho_min = 0.6.
"exact": the result is known exactly; "bound": a step would be added whose
answers do not exist, so only the range of possible results is given.

## M1 stop threshold (theta)

| theta | Stopped | Solved | |
|---|---|---|---|
| 0.0 | 7,788 | 11,710 | exact |
| 0.1 | 7,140 | 11,798 | exact |
| 0.2 | 6,751 | 11,798 | exact |
| **0.3** | **6,416** | **11,799** | observed |
| 0.4 | 5,972 | 11,388-11,832 | bound |
| 0.5 | 5,408 | 10,847-11,855 | bound |

Accuracy of the M1 stops at theta = 0.3: 6,231 / 6,416 = 97.1%.

## M3 trigger threshold (rho_min)

| rho_min | Arbitrated | Solved | |
|---|---|---|---|
| 0 (no M3) | 0 | 11,670 | exact |
| 0.3 | 2,081 | 11,724 | exact |
| 0.4 | 3,347 | 11,758 | exact |
| 0.5 | 4,454 | 11,787 | exact |
| **0.6** | **5,815** | **11,799** | observed |
| 0.7 | 6,514 | 11,217-11,916 | bound |
| 0.8 | 7,168 | 10,651-12,004 | bound |

## Accuracy of the vote on the 10 guided candidates, by consensus

| Consensus | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | **0.6** | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy (%) | 8.9 | 28.2 | 43.8 | 58.1 | 67.2 | **83.3** | 86.5 | 88.7 | 93.4 | 94.5 |

Note: the grading uses the 30 s guard of `src/guard.py`. On a slow machine, one
MATH answer can exceed it; the script then recomputes it with a 300 s limit.
