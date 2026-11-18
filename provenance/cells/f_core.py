import time as _time
STEMS = list(CONFIG['groups']['g1'] + CONFIG['groups']['g2'] + CONFIG['groups']['g3'])
ORDER = {s: i for i, s in enumerate(CONFIG['pool_order'])}
QTEXT, GI = {}, {}
_g = 0
for ds in ['gsm8k', 'math', 'svamp', 'asdiv', 'mawps', 'mathematics', 'college_math']:
    for it in DATA[ds]:
        k = ds + '|' + str(it['idx']); QTEXT[k] = it['question']; GI[k] = _g; _g += 1
assert set(BASEL) == set(QTEXT) and len(QTEXT) == 700
FULLKEYS = [k for k in sorted(BASEL, key=lambda k: GI[k]) if BASEL[k]['decision'] == 'FULL']
print('Problèmes : %d | arrêtés par M1 (base) : %d | au budget complet : %d' % (len(BASEL), len(BASEL) - len(FULLKEYS), len(FULLKEYS)))

def base_pair(k):
    d = {c['s']: c for c in BASEL[k]['cands']}
    return [dict(d['T0']), dict(d['C0'])]

def pool_of(k, new):
    return sorted(base_pair(k) + new, key=lambda c: ORDER[c['s']])

def load_state(path):
    return json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {'meta': {}, 'b1': {}, 'pool': {}, 'b4': {}, 'rows': {}}
def save_state(st, path):
    tmp = path + '.tmp'; json.dump(st, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False); os.replace(tmp, path)

def gen_n(kind, msgs, seed, n):
    mx = CONFIG['max_new_text_sampled'] if kind == 'text' else CONFIG['max_new_code_sampled']
    return _safe(msgs, mx, True, seed, n)

def gen_cands(chunk, base_seed, sampler, scorer, kinds):
    """chunk : [(clé, question, briefing)]. kinds : liste de (type, nombre, première étiquette). Retourne {clé: [candidats notés]}."""
    out = {k: [] for k, _, _ in chunk}
    for kind, n, first in kinds:
        ppb = CONFIG['ppb_sampled'][kind]; tail = PAL_TASK if kind == 'code' else SUFFIX
        for b0 in range(0, len(chunk), ppb):
            part = chunk[b0:b0 + ppb]
            msgs = [q + '\n\n' + render(b) + tail for _, q, b in part]
            res = sampler(kind, msgs, base_seed + 10 * b0 + (0 if kind == 'code' else 5), n)
            for (k, _, _), samples in zip(part, res):
                out[k] += [make_cand('%s%d' % ('C' if kind == 'code' else 'T', first + j), s, kind) for j, s in enumerate(samples)]
    for k, q, _ in chunk:
        score_cands(q, out[k], scorer)
    return out

def run_group(group, out_path, limit=None, share_below=None, loader=None, freer=None, briefer=None, reviser=None, sampler=None, scorer=None):
    """Trois phases, Meta-Agent chargé seulement quand il travaille :
    1. M2 : briefings initiaux de tous les problèmes au budget complet du groupe, puis le Meta-Agent est libéré.
    2. Le Solver produit 4 textes + 4 programmes par problème ; le Critic les note ; consensus.
    3. M3 pour les problèmes à consensus faible : le Meta-Agent est rechargé, écrit les briefings révisés, est libéré ;
       le Solver produit 4 candidats de plus ; le Critic les note."""
    sampler = sampler or gen_n; scorer = scorer or prm_scores
    loader = loader or load_qwen; freer = freer or free_meta
    briefer = briefer or make_briefs; reviser = reviser or make_revisions
    thr = CONFIG['share_below'] if share_below is None else share_below
    st = load_state(out_path)
    st['meta'] = {'config': CONFIG, 'config_sha256': CONFIG_SHA, 'group': group, 'datasets': CONFIG['groups'][group], 'gpu': GPU}
    keys = [k for k in FULLKEYS if k.split('|')[0] in CONFIG['groups'][group]]
    if limit: keys = keys[:limit]
    B = CONFIG['batch_meta']; chunks = lambda L, n: [L[i:i + n] for i in range(0, len(L), n)]
    # --- phase 1 : M2
    need = [k for k in keys if k not in st['b1']]
    if need:
        loader(); t0 = _time.time()
        for part in chunks(need, B):
            bs, ss = briefer([QTEXT[k] for k in part])
            for k, b, s in zip(part, bs, ss): st['b1'][k] = {'brief': b, 'stats': s}
            save_state(st, out_path)
            print('[M2] briefings initiaux %d/%d | %.0f min' % (len(st['b1']) - (len(keys) - len(need)), len(need), (_time.time() - t0) / 60), flush=True)
        freer()
    # --- phase 2 : candidats avec briefing initial
    todo = [k for k in keys if k not in st['pool']]; t0 = _time.time(); n = 0
    for part in chunks(todo, B):
        res = gen_cands([(k, QTEXT[k], st['b1'][k]['brief']) for k in part], CONFIG['seed0'] + 1000 * GI[part[0]], sampler, scorer,
                        [('code', 4, 1), ('text', 4, 1)])
        for k in part: st['pool'][k] = res[k]
        save_state(st, out_path); n += len(part); el = (_time.time() - t0) / 60
        print('[pool] %d/%d problèmes | %.0f min | reste ~%.0f min' % (n, len(todo), el, el / n * (len(todo) - n)), flush=True)
    # --- consensus et déclenchement de M3
    share = {k: vote_share(pool_of(k, st['pool'][k])) for k in keys}
    trig = [k for k in keys if share[k] < thr]
    st['meta']['triggered'] = len(trig); st['meta']['full_keys'] = len(keys)
    print('Consensus < %.0f %% : %d problèmes sur %d déclenchent M3' % (100 * thr, len(trig), len(keys)), flush=True)
    need = [k for k in trig if k not in st['b4']]
    if need:
        loader(); t0 = _time.time()
        for part in chunks(need, B):
            bs, ss = reviser([(QTEXT[k], answer_counts(pool_of(k, st['pool'][k]))) for k in part])
            for k, b, s in zip(part, bs, ss): st['b4'][k] = {'brief': b, 'stats': s}
            save_state(st, out_path)
            print('[M3] briefings révisés %d/%d | %.0f min' % (len(st['b4']) - (len(trig) - len(need)), len(need), (_time.time() - t0) / 60), flush=True)
        freer()
    # --- phase 3 : candidats de l'arbitrage
    todo = [k for k in trig if k not in st['rows']]; t0 = _time.time(); n = 0
    for part in chunks(todo, B):
        res = gen_cands([(k, QTEXT[k], st['b4'][k]['brief']) for k in part], CONFIG['seed0'] + 500000 + 1000 * GI[part[0]], sampler, scorer,
                        [('code', CONFIG['n_new']['code'], 5), ('text', CONFIG['n_new']['text'], 5)])
        for k in part: st['rows'][k] = {'key': k, 'share': share[k], 'cands_m4': res[k]}
        save_state(st, out_path); n += len(part); el = (_time.time() - t0) / 60
        print('[M3 cand] %d/%d | %.0f min | reste ~%.0f min' % (n, len(todo), el, el / n * (len(todo) - n)), flush=True)
    st['meta']['finished'] = True; save_state(st, out_path)
    return st
print('Pipeline du test sur 700 problèmes prêt.')
