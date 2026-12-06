# Effect of arbitration (M3), complete test sets

Recomputed from the saved results, without running the models again
(`python scripts/m3_effect.py`). Before M3: vote on the 10 guided candidates
(`final_m2`); after M3: vote on the 14 candidates (`final`). Grading: frozen checker
with the 30 s guard of `src/guard.py`, and a 300 s limit when the guard is reached
(same rule as the audit and as `scripts/threshold_sensitivity.py`).

| Dataset | M3 triggered | Fixed | Broken | McNemar p | Correct before | Correct after |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 170 | 6 | 3 | 0.51 | 117 | 120 |
| MATH | 2,978 | 152 | 61 | 4e-10 | 1,480 | 1,571 |
| SVAMP | 112 | 6 | 1 | 0.12 | 82 | 87 |
| ASDiv | 225 | 16 | 4 | 0.012 | 148 | 160 |
| MAWPS | 85 | 1 | 4 | 0.38 | 54 | 51 |
| Mathematics | 419 | 22 | 5 | 0.0015 | 298 | 315 |
| College-Math | 1,826 | 21 | 17 | 0.63 | 362 | 366 |
| **Total** | **5,815** | **224** | **95** | **4e-13** | **2,541** | **2,670** |

Net effect of M3: +129 correct answers. This agrees with the sensitivity analysis:
11,799 (observed) - 11,670 (rho_min = 0, no M3) = 129.

Note: one answer before M3 (`math|test/intermediate_algebra/1408`) takes more than 30 s
to compare. With the 300 s limit it is correct both before and after M3, so it is not
counted as fixed.
