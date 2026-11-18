"""Assemble src/meta_system.py à partir des cellules EXACTES du notebook figé des 700 problèmes
(meta700_kaggle.ipynb, empreinte 0272f859...). Seules adaptations : un seul GPU (tous les modèles sur cuda:0),
chemins, mode FAKE pour les tests hors ligne. Aucun prompt, seuil ou paramètre n'est modifié."""
import re, os
C = lambda n: open('provenance/cells/%s.py' % n, encoding='utf-8').read()
head = r'''# -*- coding: utf-8 -*-
"""Système multi-agents à méta-prompting (M1 routage, M2 briefing initial, M3 arbitrage).
Fichier GÉNÉRÉ par build_system.py à partir du notebook figé des 700 problèmes : ne pas modifier à la main.
Variables d'environnement : META_CONFIG (chemin du JSON de configuration), META_FAKE=1 (tests sans GPU)."""
import os, sys, re, json, time, math, hashlib, types
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = json.load(open(os.environ.get('META_CONFIG', os.path.join(HERE, '..', 'config', 'meta_full.json')), encoding='utf-8'))
CONFIG_SHA = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
sys.path.insert(0, os.path.join(HERE, 'matching'))
import answer_matching_v2 as v2
FAKE = os.environ.get('META_FAKE') == '1'
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
SEP = '<extra_0>'
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
try:
    import torch
except ImportError:                      # seulement pour les tests hors ligne
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=MemoryError, empty_cache=lambda: None))
'''
solver = C('c_solver')
critic = C('c_critic').replace("device_map={'': 1}", "device_map={'': 0}").replace(
    'assert torch.cuda.memory_allocated(1) < 1e9, "GPU 1 encore occupé : Run > Restart session, puis relancer les sections 1 à 4"\n', '').replace(
    'torch.cuda.memory_allocated(1)/1e9', 'torch.cuda.memory_allocated(0)/1e9').replace('Critic chargé sur GPU 1', 'Critic chargé sur GPU 0')
assert "{'': 1}" not in critic and 'memory_allocated(1)' not in critic
qwen = C('f_qwen')
qwen = qwen[:qwen.index('load_qwen()\n_t =')] + 'load_qwen()\n_t = qwen_generate(["Say OK."], "You are concise.", 8)[0]\nassert len(_t.strip()) > 0, "Le Meta-Agent ne produit rien"\nprint("Test du Meta-Agent :", repr(_t), flush=True)\n'
models = ('if not FAKE:\n' + '\n'.join('    ' + l if l.strip() else l for l in (
    "GPU = torch.cuda.get_device_name(0)\nprint('GPU :', GPU, '| %.0f Go' % (torch.cuda.get_device_properties(0).total_memory / 1e9), flush=True)\n"
    + solver + '\n' + critic + '\n' + qwen).split('\n')) + '\n')
fake = r'''
if FAKE:   # générateurs factices, déterministes, pour les tests hors ligne
    import random
    GPU = 'fake'
    def _fake_ans(seed):
        return str(random.Random(seed).choice([7, 7, 7, 8, 9]))
    def _safe(msgs, max_new, sampled, seed, n=None):
        out = []
        for i, m in enumerate(msgs):
            row = []
            for j in range(n or CONFIG['K'] if sampled else 1):
                a = _fake_ans(hash((m[:40], seed, i, j)) if sampled else hash(m[:40]))
                row.append({'text': ('Step.\n\nSo $\\boxed{%s}$.' % a) if 'Python program' not in m else '```python\nprint(%s)\n```' % a, 'n_tokens': 9, 'hit_limit': False})
            out.append(row)
        return out
    def prm_scores(question, steps):
        h = int(hashlib.md5((question + '|'.join(steps)).encode()).hexdigest(), 16)
        return [0.2 + 0.8 * (((h >> (5 * i)) % 100) / 100) for i in range(len(steps))]
    def qwen_generate(user_msgs, system, max_new):
        return [json.dumps({"problem_type": "other", "goal": "the answer", "known": ["facts"], "strategy": ["read", "solve", "check"], "pitfalls": ["units"], "check": "substitute"}) for _ in user_msgs]
'''
tools = C('c_tools')
# Correctif HPC (sans effet sur les résultats) : preexec_fn n'est pas sûr dans un processus à plusieurs fils
# (PyTorch) ; le fils peut se bloquer avant exec et Popen attend alors sans fin (blocage de 3 h 40 sur la part 2).
# Les mêmes limites (3 Go de mémoire, 8 s de CPU) sont maintenant posées par le fils lui-même, avant d'exécuter le programme.
_old_run = "cp = subprocess.run([sys.executable, '-I', pth], capture_output=True, text=True, timeout=timeout, cwd=d, preexec_fn=_limits)"
_new_run = ("cp = subprocess.run([sys.executable, '-I', '-c', _LAUNCH, pth], capture_output=True, text=True, timeout=timeout, cwd=d, "
            "stdin=subprocess.DEVNULL, start_new_session=True)")
assert tools.count(_old_run) == 1
tools = tools.replace(_old_run, _new_run).replace("def run_code(src, timeout=5):",
    "_LAUNCH = ('import resource, runpy, sys; '\n"
    "           'resource.setrlimit(resource.RLIMIT_AS, (3*1024**3, 3*1024**3)); '\n"
    "           'resource.setrlimit(resource.RLIMIT_CPU, (8, 8)); '\n"
    "           'p = sys.argv[1]; sys.argv = [p]; runpy.run_path(p, run_name=\"__main__\")')\n\n"
    "def run_code(src, timeout=5):")
pmeta = C('p_meta'); parse = C('f_parse'); rev = C('f_rev'); helpers = C('f_helpers')
# Correctif HPC : comparaison des réponses protégée contre les blocages de sympy (voir src/guard.py).
_old_m = "match = lambda a, b: v2.answers_match_v2(a, b)[0] or v2.answers_match_v2(b, a)[0]"
assert helpers.count(_old_m) == 1
helpers = helpers.replace(_old_m, "from guard import guarded, HITS as GUARD_HITS\n"
    "_m1 = lambda a, b: bool((guarded(v2.answers_match_v2, a, b) or (False,))[0])\n"
    "match = lambda a, b: _m1(a, b) or _m1(b, a)")
assert '_ESC' not in parse, "f_parse doit être la version initiale (v1)"
pipeline = r'''
# ======================================================================
# Orchestration complète : M1 (routage) -> M2 (briefing initial) -> M3 (arbitrage)
# ======================================================================
ORDER = {s: i for i, s in enumerate(CONFIG['pool_order'])}

def stage1_decision(cid0, cid1, min0, min1, theta=CONFIG['theta']):
    """M1 : arrêt si T0 et C0 sont équivalents et tous deux notés >= theta (règle du notebook de confirmation)."""
    if cid0 >= 0 and cid0 == cid1 and (min0 or 0) >= theta and (min1 or 0) >= theta:
        return 'STOP'
    return 'FULL'

def gen_n(kind, msgs, seed, n):
    mx = CONFIG['max_new_text_sampled'] if kind == 'text' else CONFIG['max_new_code_sampled']
    return _safe(msgs, mx, True, seed, n)

def gen_cands(chunk, base_seed, kinds, sampler=None, scorer=None):
    """chunk : [(clé, question, briefing)]. kinds : [(type, nombre, première étiquette)]."""
    sampler = sampler or gen_n; scorer = scorer or prm_scores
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

def process_chunk(jobs):
    """jobs : [(clé, question, indice global)]. Ne reçoit JAMAIS la réponse de référence."""
    qs = [q for _, q, _ in jobs]
    T0 = [r[0] for r in _safe([q + SUFFIX for q in qs], CONFIG['max_new_text_greedy'], False, 0)]
    C0 = [r[0] for r in _safe([q + PAL_TASK for q in qs], CONFIG['max_new_code_greedy'], False, 0)]
    recs = {}
    for (k, q, gi), t, c in zip(jobs, T0, C0):
        pair = [make_cand('T0', t, 'text'), make_cand('C0', c, 'code')]
        score_cands(q, pair, prm_scores)
        cid, reps = cluster(pair)
        dec = stage1_decision(cid[0], cid[1], pair[0].get('min'), pair[1].get('min'))
        recs[k] = {'key': k, 'decision': dec, 'pair': pair, 'final': pair[0]['a'] if dec == 'STOP' else None}
    full = [(k, q, gi) for k, q, gi in jobs if recs[k]['decision'] == 'FULL']
    if not full:
        return list(recs.values())
    # M2 : briefing initial
    briefs, stats = make_briefs([q for _, q, _ in full])
    for (k, _, _), b, s in zip(full, briefs, stats):
        recs[k].update(brief1=b, stats1=s)
    res = gen_cands([(k, q, recs[k]['brief1']) for k, q, _ in full], CONFIG['seed0'] + 1000 * full[0][2], [('code', CONFIG['K'], 1), ('text', CONFIG['K'], 1)])
    trig = []
    for k, q, gi in full:
        pool = sorted(recs[k]['pair'] + res[k], key=lambda c: ORDER[c['s']])
        recs[k].update(pool=pool, share=vote_share(pool), final_m2=wvote(pool))
        if recs[k]['share'] < CONFIG['share_below']:
            trig.append((k, q, gi))
        else:
            recs[k]['final'] = recs[k]['final_m2']
    # M3 : arbitrage
    if trig:
        b4, s4 = make_revisions([(q, answer_counts(recs[k]['pool'])) for k, q, _ in trig])
        for (k, _, _), b, s in zip(trig, b4, s4):
            recs[k].update(brief4=b, stats4=s)
        res4 = gen_cands([(k, q, recs[k]['brief4']) for k, q, _ in trig], CONFIG['seed0'] + 500000 + 1000 * trig[0][2],
                         [('code', CONFIG['n_new']['code'], 5), ('text', CONFIG['n_new']['text'], 5)])
        for k, _, _ in trig:
            recs[k]['cands_m4'] = res4[k]
            recs[k]['final'] = wvote(recs[k]['pool'] + res4[k])
    return list(recs.values())
print('Système prêt | configuration %s | mode %s' % (CONFIG_SHA[:16], 'FAKE' if FAKE else 'GPU'), flush=True)
'''
src = (head + '\n# ===== Modèles (Solver, Critic, Meta-Agent) =====\n' + models +
       '\n# ===== Outils de génération (notebook figé) =====\n' + tools + fake +
       '\n# ===== Meta-Agent : prompts, filtre anti-fuite (notebook figé) =====\n' + pmeta + '\n' + parse + '\n' + rev +
       '\n# ===== Vote, consensus (notebook figé) =====\n' + helpers + pipeline)
open('src/meta_system.py', 'w', encoding='utf-8').write(src)
print('src/meta_system.py :', len(src.splitlines()), 'lignes')
