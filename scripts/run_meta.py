#!/usr/bin/env python
"""Lance le système à méta-prompting sur un ou plusieurs jeux de données.

Exemples :
  python scripts/run_meta.py --data data/sample700 --datasets gsm8k --limit 2 --out $PROJ/runs/smoke
  python scripts/run_meta.py --data data/sample700 --out $PROJ/runs/sample700 --shard 0/4

Chaque fichier de données est une liste JSON d'objets {"idx": ..., "question": ...}
(le champ "reference_answer" peut être présent : il est retiré avant le calcul et n'est jamais lu ici).
Reprise automatique : relancer la même commande continue là où le calcul s'était arrêté.
"""
import argparse, faulthandler, glob, json, os, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True, help='dossier contenant <jeu>.json')
ap.add_argument('--datasets', default='', help='liste séparée par des virgules (défaut : tous les fichiers du dossier)')
ap.add_argument('--out', required=True, help='dossier de sortie')
ap.add_argument('--shard', default='0/1', help='i/n : ne traite que la i-ème part sur n')
ap.add_argument('--limit', type=int, default=0, help='nombre maximal de problèmes par jeu (test)')
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import meta_system as M

CANON = ['gsm8k', 'math', 'svamp', 'asdiv', 'mawps', 'mathematics', 'college_math']   # même ordre que le notebook (indices globaux, graines)
files = sorted(glob.glob(os.path.join(a.data, '*.json')), key=lambda f: (CANON.index(os.path.basename(f)[:-5]) if os.path.basename(f)[:-5] in CANON else 99, f))
names = [os.path.basename(f)[:-5] for f in files]
wanted = [d for d in a.datasets.split(',') if d] or names
missing = [d for d in wanted if d not in names]
assert not missing, 'Jeux absents du dossier : %s' % missing
jobs, gi = [], 0
for f, ds in zip(files, names):
    items = json.load(open(f, encoding='utf-8'))
    for pos, it in enumerate(items):
        if ds in wanted and not (a.limit and pos >= a.limit):
            jobs.append((ds + '|' + str(it['idx']), it['question'], gi))   # la référence n'est pas transmise
        gi += 1
i, n = map(int, a.shard.split('/'))
B = M.CONFIG['batch_greedy']
batches = [jobs[k:k + B] for k in range(0, len(jobs), B)]
mine = [b for j, b in enumerate(batches) if j % n == i]          # répartition fixe : les parts ne se recouvrent jamais

os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, 'shard_%d_of_%d.json' % (i, n))
st = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {'meta': {}, 'rows': {}}
PREV_HITS = st['meta'].get('guard_hits', [])
st['meta'] = {'config': M.CONFIG, 'config_sha256': M.CONFIG_SHA, 'gpu': M.GPU, 'datasets': wanted, 'shard': a.shard, 'limit': a.limit}
def save():
    tmp = path + '.tmp'; json.dump(st, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False); os.replace(tmp, path)
todo = [b for b in mine if not all(k in st['rows'] for k, _, _ in b)]
print('Part %s : %d problèmes, %d lots à traiter (%d déjà faits)' % (a.shard, sum(len(b) for b in mine), len(todo), len(mine) - len(todo)), flush=True)
t0 = time.time()
for j, b in enumerate(todo, 1):
    faulthandler.dump_traceback_later(1200, exit=False)   # si un lot dépasse 20 min : la pile est écrite dans le journal (diagnostic)
    for r in M.process_chunk(b):
        st['rows'][r['key']] = r
    faulthandler.cancel_dump_traceback_later()
    st['meta']['guard_hits'] = PREV_HITS + [list(h) for h in M.GUARD_HITS]
    save()
    el = (time.time() - t0) / 60
    nst = sum(r['decision'] == 'STOP' for r in st['rows'].values())
    n3 = sum('cands_m4' in r for r in st['rows'].values())
    print('[%d/%d lots] %d problèmes | %.1f min | reste ~%.0f min | M1 arrêts %d | M3 %d | garde-fou %d' % (j, len(todo), len(st['rows']), el, el / j * (len(todo) - j), nst, n3, len(M.GUARD_HITS)), flush=True)
st['meta']['finished'] = True; save()
print('Terminé :', path)
