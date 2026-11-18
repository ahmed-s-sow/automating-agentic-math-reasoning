# Checksums

These SHA-256 hashes identify the exact files used for all the runs reported in the thesis.
None of these files has been changed since the runs.

## Code and configuration

| SHA-256 | File |
|---|---|
| `c742f2cbb203378d8d65971fe0bee3fe5fc9f6adb821bc0dd824c3258d2f3d16` | `src/meta_system.py` |
| `4b43c0da3ba92797e8ec41c9a89319cf4dc633fa64e9edb60129baff57f29752` | `src/guard.py` |
| `7583cceee89eab274cbf8501c73351157caf0f94eb577ed648fda449ca2ccb77` | `src/matching/answer_matching.py` |
| `e2b8544eafc0c04df55b4fed8ff098ab73bf29db8cde02645695e329121d697c` | `src/matching/answer_matching_v2.py` |
| `022d66559e8f5efbc28c709f79014185dee5fa2eb02204772dc4fcc5aa26303c` | `scripts/run_meta.py` |
| `fb15e044c657cfff503d196b5e14b99656696fb4a93227636aebf91cc6f543e8` | `scripts/evaluate.py` |
| `d9e757dda9ce17a479d0b72bef3213ac7ba62318abb9933fe24325efffee9df7` | `slurm/run_meta.sbatch` |
| `5c26633878b0deda227f9ced52c87a9faf0b2a4ac32252ba383fe611ec8da8e7` | `config/meta_full.json` |
| `fbaf2f4deae1278ebd79192311786806f8df40e31a299c3b02d7dfcd50d7afcf` | `build_system.py` |
| `0272f859687c02ba403b710f5a61dc85a94a0191c465997feab82a6d79bc6ff6` | `provenance/meta700_kaggle.ipynb` |

The hashes of the complete test sets are in `data/full/MANIFEST.txt`.

## Data of the 700-problem sample

| SHA-256 | File |
|---|---|
| `e6cfedfe7e042c2a7f92c0c598a544deefa8d09f8d55bd3dde5f291af89fc956` | `data/sample700/gsm8k.json` |
| `33431ba060af494f9c4cf7b8b0d01d185c19239af2d8169390adb8e77fb47c3f` | `data/sample700/math.json` |
| `8551c6731423b67791db4d3946a8ca3ea17ec5e29d934a7d14bb7b5b4a46c9f3` | `data/sample700/svamp.json` |
| `65c34e2fa7c855fff770f1bc1b310202a503ce73ed631d8fe8e9a738282000a7` | `data/sample700/asdiv.json` |
| `cef6b414c4a1074e42c37835975f4fb4d3ae18a728f82ed6a4fb0126871f41b1` | `data/sample700/mawps.json` |
| `7d23e13f756cc1e5d9824533d6ab9808db79c0055c9c65ac6c239e609b713d07` | `data/sample700/mathematics.json` |
| `161fe652ddbcd36bcbda1c3febb694233706ef44af10c5b4dbc686981986baba` | `data/sample700/college_math.json` |

## Configuration hashes

A configuration hash is the SHA-256 of the configuration dictionary
(`json.dumps(CONFIG, sort_keys=True)`). It is printed at start-up and saved in every result file.

| Hash | Where | Meaning |
|---|---|---|
| `12202544ca51f09d...` | `config/meta_full.json`, all HPCC result files | Configuration of the HPCC runs (sample and complete test sets) |
| `2a8017b753345e0f...` | `provenance/CONFIG_SHA.txt` (line 1) | Configuration of the frozen Kaggle notebook (first run of the sample) |
| `3cb56b4d8fae2e2b...` | `provenance/CONFIG_SHA.txt` (line 2) | The 700 problems embedded in the Kaggle notebook |
| `ca8c143d1701d223...` | `provenance/CONFIG_SHA.txt` (line 3) | The results of the base system embedded in the Kaggle notebook |

### Why the Kaggle and HPCC configuration hashes differ

The models, prompts, thresholds and voting rule are the same. The differences are:

- On Kaggle, the greedy candidates T0 and C0 were taken from an earlier run of the base
  system (embedded in the notebook). On the HPCC, they are generated again, which needs
  three extra settings: `max_new_text_greedy = 2048`, `max_new_code_greedy = 800` and
  `batch_greedy = 4`.
- Fields that do not change the computation were removed: the hashes of the embedded data,
  the LEMMA reference values and the dataset groups.

## How to check

```bash
python -c "import hashlib,sys;[print(hashlib.sha256(open(f,'rb').read()).hexdigest(),f) for f in sys.argv[1:]]" src/meta_system.py src/guard.py src/matching/*.py scripts/run_meta.py scripts/evaluate.py slurm/run_meta.sbatch config/meta_full.json build_system.py provenance/meta700_kaggle.ipynb data/sample700/*.json
```