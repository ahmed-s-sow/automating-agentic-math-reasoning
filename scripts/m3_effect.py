"""Effect of arbitration (M3), recomputed from the saved results.

For every problem where M3 was triggered, the answer before M3 (final_m2, vote on the
10 guided candidates) and the answer after M3 (final, vote on the 14 candidates) are graded
with the same rule as scripts/threshold_sensitivity.py: the frozen checker, with the 30-second
safeguard, and a 300-second limit when the safeguard is reached (as in the audit).

Gives, for each dataset: M3 triggered, fixed, broken, exact McNemar p-value,
and the number of correct answers before and after M3.

Usage (from the code/ folder):
    python scripts/m3_effect.py --runs /tmp/check_runs/runs/full
"""
import argparse, collections, glob, json, os, sys, time
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from threshold_sensitivity import ROOT, correct   # same grading as the sensitivity analysis

ORDER = ["gsm8k", "math", "svamp", "asdiv", "mawps", "mathematics", "college_math"]


def mcnemar(b, c):                        # exact two-sided binomial test of b out of b + c
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "full"))
    args = ap.parse_args()

    ref = {}
    for f in glob.glob(os.path.join(args.data, "*.json")):
        ds = os.path.basename(f)[:-5]
        for d in json.load(open(f)):
            ref[f"{ds}|{d['idx']}"] = d["reference_answer"]
    rows = {}
    for f in glob.glob(os.path.join(args.runs, "*.json")):
        rows.update(json.load(open(f))["rows"])
    m3 = {k: r for k, r in rows.items() if "cands_m4" in r}
    print(f"{len(rows)} problems read, M3 triggered on {len(m3)}\n", flush=True)

    S = collections.defaultdict(lambda: collections.Counter())
    for i, (k, r) in enumerate(m3.items(), 1):
        ds = k.split("|")[0]
        t = time.time()
        before = correct(r["final_m2"], ref[k])
        t_before = time.time() - t
        after = correct(r["final"], ref[k])
        if t_before > 30:
            print(f"  slow comparison (> 30 s) before M3: {k} -> {'correct' if before else 'wrong'}",
                  flush=True)
        for s in (S[ds], S["TOTAL"]):
            s["n"] += 1
            s["before"] += before
            s["after"] += after
            s["fixed"] += (not before) and after
            s["broken"] += before and (not after)
        if i % 1000 == 0:
            print(f"  {i}/{len(m3)} problems processed", flush=True)

    print(f"\n{'dataset':14s}{'M3':>7s}{'fixed':>7s}{'broken':>8s}{'p':>11s}"
          f"{'before':>8s}{'after':>7s}")
    for ds in [d for d in ORDER if d in S] + [d for d in S if d not in ORDER and d != "TOTAL"] + ["TOTAL"]:
        s = S[ds]
        print(f"{ds:14s}{s['n']:7d}{s['fixed']:7d}{s['broken']:8d}"
              f"{mcnemar(s['fixed'], s['broken']):11.2g}{s['before']:8d}{s['after']:7d}")
    t = S["TOTAL"]
    print(f"\nNet effect of M3: {t['fixed'] - t['broken']:+d} "
          f"({t['before']} -> {t['after']} correct answers)")


if __name__ == "__main__":
    main()