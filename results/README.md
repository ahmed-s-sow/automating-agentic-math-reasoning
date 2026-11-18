# Results

`runs.tar.gz` contains the raw outputs of the two runs reported in the thesis, made on the
MSU ICER HPCC with the code of this repository (configuration hash `12202544ca51f09d`).

SHA-256 of the archive:
`4ad342634bf01589b11834503de961a770b45263a421273b1fc43dfee9b06ee7`

| Folder | Problems | Parts | GPU |
|---|---:|---:|---|
| `runs/full/` | 15,485 (complete test sets) | 52 | NVIDIA H200 |
| `runs/sample700/` | 700 (100 per dataset) | 4 | 3 × NVIDIA H200, 1 × NVIDIA A100 80 GB |

The first run of the sample, on Kaggle (2 × T4), is not included; it was made with the
notebook in `provenance/`.

## Grading the results again

```bash
mkdir -p /tmp/check && tar xzf results/runs.tar.gz -C /tmp/check
python scripts/evaluate.py --data data/full      --runs /tmp/check/runs/full
python scripts/evaluate.py --data data/sample700 --runs /tmp/check/runs/sample700
```

Expected results:
- complete test sets: 76.2% overall (11,799 / 15,485), average of the 7 datasets 82.2%;
- sample: 83.0% (581 / 700).

## File format

Each file `shard_<i>_of_<n>.json` has two parts:

- `meta`: the configuration and its hash, the GPU, the datasets and the part number
  (`guard_hits` lists the comparisons stopped by the safeguard, if any).
- `rows`: one record per problem, with key `<dataset>|<idx>`.

Main fields of a record:

| Field | Meaning |
|---|---|
| `decision` | `STOP` (stopped by M1 after 2 candidates) or `FULL` |
| `pair` | The two greedy candidates T0 (text) and C0 (program) |
| `final` | Final answer of the system |
| `brief1`, `stats1` | Initial briefing (M2) and what happened to it (leak, retry, removed items, fallback) |
| `pool` | The 10 candidates after M2 |
| `share` | Consensus of the 10 candidates |
| `final_m2` | Answer of the vote before M3 |
| `brief4`, `stats4`, `cands_m4` | Revised briefing (M3), its statistics and the 4 extra candidates (only if M3 was triggered) |

Each candidate has: `s` (name: T0, C0, T1, ...), `a` (extracted answer), `t` (generated text
or program), `min` (Critic score: lowest step score), `mean`, `n_steps`, `n_tokens`, `last`
(last printed line, for programs) and `hit_limit` (generation stopped by the length limit).

The reference answers are **not** in these files: they are only in `data/`, and are read
only by `scripts/evaluate.py`.