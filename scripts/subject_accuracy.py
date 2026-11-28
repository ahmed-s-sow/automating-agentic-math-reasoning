"""Accuracy by subject on MATH and College-Math, from the saved runs.

No GPU and no model are needed: the script only re-grades the final answers saved in the runs,
with the same frozen answer checker (src/matching/answer_matching_v2.py) and the same 30-second
safeguard (src/guard.py) as scripts/evaluate.py. If a comparison reaches the 30-second safeguard
(this depends on the speed of the computer), it is computed again with a limit of 300 seconds,
as in the audit of the thesis.

Usage (from the code/ folder):
    python scripts/subject_accuracy.py --runs /tmp/check_runs/runs/full

Expected totals: MATH 3475 / 5000, College-Math 1150 / 2818.
"""
import argparse, collections, glob, json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "matching"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import answer_matching_v2 as v2          # frozen answer checker
from guard import guarded                # 30-second safeguard

SUBJECT_FIELD = {"math": "type", "college_math": "data_topic"}


def wilson(x, n, z=1.96):
    p = x / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def is_correct(answer, reference, slow, idx):
    if answer is None:
        return False
    res = guarded(v2.answers_match_v2, answer, reference)            # 30 s, as in evaluate.py
    if res is None:                                                    # safeguard reached
        res = guarded(v2.answers_match_v2, answer, reference, limit=300.0) or (False,)
        slow.append((idx, bool(res[0])))
    return bool(res[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder with the shard_*.json files of the complete test sets")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "full"))
    ap.add_argument("--max", type=int, default=0, help=argparse.SUPPRESS)   # quick test only
    args = ap.parse_args()

    rows = {}
    for f in glob.glob(os.path.join(args.runs, "*.json")):
        rows.update(json.load(open(f))["rows"])
    print(f"{len(rows)} problems read from {args.runs}\n")

    for ds, field in SUBJECT_FIELD.items():
        data = json.load(open(os.path.join(args.data, ds + ".json")))
        if args.max:
            data = data[: args.max]
        n, x, slow = collections.Counter(), collections.Counter(), []
        for i, d in enumerate(data, 1):
            key = f"{ds}|{d['idx']}"
            subject = d[field].replace("college_math.", "")
            n[subject] += 1
            x[subject] += is_correct(rows[key]["final"], d["reference_answer"], slow, d["idx"])
            if i % 500 == 0:
                print(f"  {ds}: {i}/{len(data)} graded", flush=True)
        print(f"\n{ds}: {sum(x.values())} / {sum(n.values())} correct")
        if slow:
            print(f"  comparisons recomputed with the 300 s limit: {slow}")
        print(f"  {'Subject':26s} {'n':>6s} {'correct':>8s} {'acc.':>6s}  95% CI")
        for s in sorted(n, key=lambda s: -x[s] / n[s]):
            lo, hi = wilson(x[s], n[s])
            print(f"  {s:26s} {n[s]:6d} {x[s]:8d} {100 * x[s] / n[s]:6.1f}  [{lo:.1f}, {hi:.1f}]")
        print()


if __name__ == "__main__":
    main()
