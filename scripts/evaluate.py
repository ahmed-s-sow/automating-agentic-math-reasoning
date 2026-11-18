#!/usr/bin/env python
"""Note les résultats (toutes les parts d'un dossier) contre les réponses de référence et compare avec LEMMA.
  python scripts/evaluate.py --data data/sample700 --runs $PROJ/runs/sample700
La référence n'est lue QUE dans ce script, jamais pendant le calcul."""
import argparse, glob, json, math, os, sys
ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--runs', required=True)
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src', 'matching'))
import answer_matching_v2 as v2
LEMMA = {'gsm8k': (80.4, 83.0), 'math': (50.6, 51.7), 'svamp': (81.6, 82.1), 'asdiv': (89.8, 90.4),
         'mawps': (90.9, 91.9), 'mathematics': (61.6, 65.8), 'college_math': (35.6, 35.2)}   # DeepSeekMath-7B : 88,9k / + MetaMath
REF, INS = {}, {}
for f in glob.glob(os.path.join(a.data, '*.json')):
    ds = os.path.basename(f)[:-5]
    for it in json.load(open(f, encoding='utf-8')):
        REF[ds + '|' + str(it['idx'])] = it.get('reference_answer'); INS[ds + '|' + str(it['idx'])] = it.get('in_sample700', False)
rows, shas = {}, set()
for f in sorted(glob.glob(os.path.join(a.runs, 'shard_*.json'))):
    s = json.load(open(f, encoding='utf-8')); shas.add(s['meta']['config_sha256'])
    if not s['meta'].get('finished'): print('ATTENTION : part non terminée :', f)
    rows.update(s['rows'])
assert len(shas) <= 1, 'Configurations différentes entre les parts : %s' % shas
sys.path.insert(0, os.path.join(HERE, '..', 'src')); from guard import guarded, HITS
ok = lambda k, ans: bool(ans is not None and (guarded(v2.answers_match_v2, ans, REF[k]) or (False,))[0])
def wilson(c, n, z=1.96):
    p = c / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (m - h), 100 * (m + h)
print('Configuration :', list(shas)[0][:16] if shas else '-', '| problèmes :', len(rows))
print('%-13s %6s %9s %16s %8s %8s' % ('Jeu', 'n', 'Précision', 'IC95', 'LEMMA', 'LEMMA+MM'))
tot = tn = 0; per = []
for ds in sorted({k.split('|')[0] for k in rows}):
    ks = [k for k in rows if k.startswith(ds + '|')]; c = sum(ok(k, rows[k]['final']) for k in ks); n = len(ks)
    lo, hi = wilson(c, n); tot += c; tn += n; per.append(100 * c / n)
    la, lb = LEMMA.get(ds, (float('nan'),) * 2)
    print('%-13s %6d %8.1f%% [%5.1f ; %5.1f] %7.1f%% %7.1f%%' % (ds, n, 100 * c / n, lo, hi, la, lb))
if tn:
    lo, hi = wilson(tot, tn)
    print('%-13s %6d %8.1f%% [%5.1f ; %5.1f]   moyenne des jeux : %.1f%%' % ('TOTAL', tn, 100 * tot / tn, lo, hi, sum(per) / len(per)))
    ex = [k for k in rows if not INS.get(k)]
    if len(ex) < len(rows):
        ce = sum(ok(k, rows[k]['final']) for k in ex); lo, hi = wilson(ce, len(ex))
        print('%-13s %6d %8.1f%% [%5.1f ; %5.1f]   (sans les problèmes des 700 de l\'échantillon)' % ('HORS ÉCH.', len(ex), 100 * ce / len(ex), lo, hi))
    st = sum(r['decision'] == 'STOP' for r in rows.values()); m3 = sum('cands_m4' in r for r in rows.values())
    fb1 = sum(r.get('stats1', {}).get('fallback', False) for r in rows.values()); fb3 = sum(r.get('stats4', {}).get('fallback', False) for r in rows.values())
    print('M1 arrêts : %d | M2 : %d | M3 : %d | replis génériques M2 : %d, M3 : %d' % (st, tn - st, m3, fb1, fb3))
if HITS: print('Garde-fou déclenché pendant la notation :', len(HITS), HITS[:3])
