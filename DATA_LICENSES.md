# Data sources and licenses

The folders `data/full/` and `data/sample700/` contain the test sets of seven public
datasets, converted to a common format (`idx`, `question`, `reference_answer`).
They are included only to make the evaluation of this thesis reproducible.

**The MIT license of this repository applies to the code only, not to the data.**
Each dataset keeps its own license, given below. If you use these data, please cite
the original papers.

| Dataset | Original paper | License | Version used |
|---|---|---|---|
| GSM8K | Cobbe et al., 2021 | MIT | Qwen2.5-Math evaluation files |
| MATH | Hendrycks et al., 2021 | MIT | Qwen2.5-Math evaluation files (full test set, 5,000 problems) |
| SVAMP | Patel et al., 2021 | MIT | Qwen2.5-Math evaluation files |
| ASDiv | Miao et al., 2020 | **CC BY-NC 4.0** (non-commercial use only) | Qwen2.5-Math evaluation files |
| MAWPS | Koncel-Kedziorski et al., 2016 | No explicit license found | RefAug repository (duplicates removed) |
| Mathematics (DeepMind) | Saxton et al., 2019 | Apache 2.0 | RefAug repository |
| College-Math | Tang et al., 2024 (MathScale) | Apache 2.0, to our knowledge (questions from CC BY 3.0 textbooks) | Qwen2.5-Math evaluation files |

These are the same versions as those used by LEMMA (Pan et al., 2025), so that the
results can be compared directly.

## Changes made to the original files

- **Common format:** each problem has the fields `idx`, `question` and `reference_answer`.
- **GSM8K:** the reference is the number after `####`, without thousands separators.
- **ASDiv:** the unit in brackets is removed from the reference (for example `9 (apples)` becomes `9`).
- **SVAMP:** the context and the question are joined.
- **MAWPS:** whole numbers such as `43.0` are written `43`; repeated questions are kept only once (2,354 lines become 2,133 problems).
- **Mathematics, MATH, College-Math:** unchanged.

The SHA-256 hash of each file is given in `data/full/MANIFEST.txt`.

## Sources

- Qwen2.5-Math evaluation data: https://github.com/QwenLM/Qwen2.5-Math (Apache 2.0)
- RefAug data: https://github.com/ytyz1307zzh/RefAug
- `data/sample700/` contains 100 problems drawn at random from each dataset; 691 of them
  are also in `data/full/`.

## Notice

ASDiv is licensed for non-commercial use only. The license of MAWPS is not stated by its
authors. If you are a dataset author and want a file removed, please open an issue.