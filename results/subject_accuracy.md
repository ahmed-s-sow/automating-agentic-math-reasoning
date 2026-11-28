# Accuracy by subject (MATH and College-Math)

Obtained with `scripts/subject_accuracy.py` on the runs of the complete test sets
(`results/runs.tar.gz`), with the frozen answer checker. No GPU is needed.

```bash
mkdir -p /tmp/check_runs && tar xzf results/runs.tar.gz -C /tmp/check_runs
python scripts/subject_accuracy.py --runs /tmp/check_runs/runs/full
```

| MATH subject | n | Correct | Accuracy (%) | 95% CI |
|---|---:|---:|---:|---|
| Algebra | 1,187 | 1,056 | 89.0 | [87.1, 90.6] |
| Prealgebra | 871 | 734 | 84.3 | [81.7, 86.5] |
| Number theory | 540 | 405 | 75.0 | [71.2, 78.5] |
| Counting and probability | 474 | 317 | 66.9 | [62.5, 71.0] |
| Geometry | 479 | 260 | 54.3 | [49.8, 58.7] |
| Intermediate algebra | 903 | 448 | 49.6 | [46.4, 52.9] |
| Precalculus | 546 | 255 | 46.7 | [42.6, 50.9] |
| **Total** | **5,000** | **3,475** | **69.5** | [68.2, 70.8] |

| College-Math subject | n | Correct | Accuracy (%) | 95% CI |
|---|---:|---:|---:|---|
| Algebra | 1,000 | 686 | 68.6 | [65.7, 71.4] |
| Calculus | 500 | 211 | 42.2 | [37.9, 46.6] |
| Vector calculus | 110 | 46 | 41.8 | [33.0, 51.2] |
| Precalculus | 500 | 169 | 33.8 | [29.8, 38.1] |
| Probability | 139 | 27 | 19.4 | [13.7, 26.8] |
| Differential equations | 309 | 6 | 1.9 | [0.9, 4.2] |
| Linear algebra | 260 | 5 | 1.9 | [0.8, 4.4] |
| **Total** | **2,818** | **1,150** | **40.8** | [39.0, 42.6] |

Two comparisons reach the 30-second safeguard on slower computers
(`test/intermediate_algebra/1408`, `test/algebra/1928`); the script computes them again
with a 300-second limit, as in the audit, so the totals do not depend on the computer.
Python 3.12 may print `SyntaxWarning` lines while sympy reads some College-Math answers;
they do not change any result.