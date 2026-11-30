"""Sensitivity of the results to the thresholds theta (M1 stop) and rho_min (M3 trigger),
recomputed on the complete test sets from the saved runs. No GPU and no model are needed.

- A smaller theta stops more problems after T0 and C0, and a smaller rho_min removes some
  arbitrations: the answers needed are saved, so the result is EXACT.
- A larger theta, or a larger rho_min, adds steps that were never computed: we give the
  range of possible results (all these problems wrong / all right): BOUND.

Answers are compared with the frozen checker, as in the system (M1 agreement and clusters)
and in scripts/evaluate.py (grading). A comparison that reaches the 30-second safeguard is
computed again with a 300-second limit, as in the audit of the thesis.

Usage (from the code/ folder):
    python scripts/threshold_sensitivity.py --runs /tmp/check_runs/runs/full
"""
import argparse, collections, glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "matching"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import answer_matching_v2 as v2
from guard import guarded

THETAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
RHOS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
THETA0, RHO0 = 0.3, 0.6


def cmp(a, b):
    res = guarded(v2.answers_match_v2, a, b)
    if res is None:
        res = guarded(v2.answers_match_v2, a, b, limit=300.0) or (False,)
    return bool(res[0])


def empty(a):
    return a is None or str(a).strip() == ""


def correct(a, ref):                      # grading, as in scripts/evaluate.py
    return (not empty(a)) and cmp(a, ref)


def agree(a, b):                          # M1 agreement, as in the system (both directions)
    return (not empty(a)) and (not empty(b)) and (cmp(a, b) or cmp(b, a))


def tenths(x):                            # consensus values are multiples of 1/10 or 1/14
    return round(x * 1000)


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
    print(f"{len(rows)} problems read\n", flush=True)

    P = []
    for i, (k, r) in enumerate(rows.items(), 1):
        t0, c0 = r["pair"]
        p = {"stop": r["decision"] == "STOP", "m3": "cands_m4" in r,
             "minT": t0.get("min") or 0.0, "minC": c0.get("min") or 0.0}
        p["final_ok"] = correct(r["final"], ref[k])
        if p["stop"]:
            p["agree"], p["t0_ok"] = True, p["final_ok"]
        else:
            p["agree"] = agree(t0["a"], c0["a"])
            p["t0_ok"] = correct(t0["a"], ref[k]) if p["agree"] else None
            p["share"] = r["share"]
            p["m2_ok"] = correct(r["final_m2"], ref[k]) if p["m3"] else p["final_ok"]
        P.append(p)
        if i % 1000 == 0:
            print(f"  {i}/{len(rows)} problems processed", flush=True)

    N = len(P)
    base = sum(p["final_ok"] for p in P)
    print(f"\nObserved (theta = {THETA0}, rho_min = {RHO0}): {base} / {N} correct\n")

    print("theta   stopped   solved            status")
    for th in THETAS:
        stop = [p for p in P if p["agree"] and p["minT"] >= th and p["minC"] >= th]
        if th < THETA0:
            new = [p for p in stop if not p["stop"]]
            solved = base - sum(p["final_ok"] for p in new) + sum(p["t0_ok"] for p in new)
            print(f"{th:5.1f} {len(stop):9d}   {solved:6d}            exact")
        elif th == THETA0:
            print(f"{th:5.1f} {len(stop):9d}   {base:6d}            observed")
        else:
            moved = [p for p in P if p["stop"] and not (p["minT"] >= th and p["minC"] >= th)]
            lo = base - sum(p["final_ok"] for p in moved)
            print(f"{th:5.1f} {len(stop):9d}   {lo:6d}-{lo + len(moved):<6d}     bound")

    full = [p for p in P if not p["stop"]]
    print("\nrho_min arbitrated  solved            status")
    for rho in RHOS:
        trig = [p for p in full if tenths(p["share"]) < tenths(rho)]
        if rho < RHO0:
            back = [p for p in full if p["m3"] and tenths(p["share"]) >= tenths(rho)]
            solved = base - sum(p["final_ok"] for p in back) + sum(p["m2_ok"] for p in back)
            print(f"{rho:5.1f} {len(trig):10d}   {solved:6d}            exact")
        elif rho == RHO0:
            print(f"{rho:5.1f} {len(trig):10d}   {base:6d}            observed")
        else:
            moved = [p for p in full if not p["m3"] and tenths(p["share"]) < tenths(rho)]
            lo = base - sum(p["final_ok"] for p in moved)
            print(f"{rho:5.1f} {len(trig):10d}   {lo:6d}-{lo + len(moved):<6d}     bound")

    print("\nM1: accuracy of T0")
    a = [p for p in P if p["agree"] and p["minT"] >= THETA0 and p["minC"] >= THETA0]
    print(f"  T0 and C0 agree, both scores >= {THETA0}: {sum(p['t0_ok'] for p in a)}/{len(a)}"
          f" = {100 * sum(p['t0_ok'] for p in a) / len(a):.1f}%")

    print("\nVote on the 10 guided candidates: accuracy by consensus")
    by = collections.defaultdict(list)
    for p in full:
        by[round(p["share"], 1)].append(p["m2_ok"])
    for s in sorted(by):
        v = by[s]
        print(f"  consensus {s:.1f}: {sum(v):5d}/{len(v):5d} = {100 * sum(v) / len(v):5.1f}%")


if __name__ == "__main__":
    main()
