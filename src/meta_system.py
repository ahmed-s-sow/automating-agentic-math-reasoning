# -*- coding: utf-8 -*-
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

# ===== Modèles (Solver, Critic, Meta-Agent) =====
if not FAKE:
    GPU = torch.cuda.get_device_name(0)
    print('GPU :', GPU, '| %.0f Go' % (torch.cuda.get_device_properties(0).total_memory / 1e9), flush=True)
    import os
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # limite la fragmentation de la mémoire GPU
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'   # supprime les avertissements « forked » (sans effet sur les résultats)
    import time, re, json, math, os, sys, torch, transformers
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM, BitsAndBytesConfig

    MODEL = 'deepseek-ai/deepseek-math-7b-instruct'
    t0 = time.time()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={'': 0}).eval()
    CTX = model.config.max_position_embeddings
    BOS = '<｜begin▁of▁sentence｜>'; EOS = '<｜end▁of▁sentence｜>'
    raw = Tokenizer.from_file(hf_hub_download(MODEL, 'tokenizer.json'))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token=BOS, eos_token=EOS, pad_token=EOS, padding_side='left')
    SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
    def build_user(msg):
        return BOS + 'User: ' + msg + '\n\nAssistant:'
    _p = build_user("What is 2+3?" + SUFFIX)
    _ids = tok(_p, add_special_tokens=False)['input_ids']
    assert tok.decode(_ids) == _p, "Tokenizer incorrect : arrêter ici"
    assert _ids.count(tok.bos_token_id) == 1
    print('Solver chargé sur GPU 0 en %.0f s | contexte %d | VRAM %.1f Go | transformers %s' %
          (time.time() - t0, CTX, torch.cuda.memory_allocated(0)/1e9, transformers.__version__))

    import gc
    # Libère une éventuelle copie précédente du Critic (ré-exécution de la cellule)
    for _n in ('pmodel', 'skeleton'):
        if _n in globals():
            del globals()[_n]
    gc.collect(); torch.cuda.empty_cache()
    from transformers import AutoTokenizer, AutoModel, AutoConfig
    PRM = 'Qwen/Qwen2.5-Math-PRM-7B'
    t0 = time.time()
    ptok = AutoTokenizer.from_pretrained(PRM, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(PRM, trust_remote_code=True)
    try:
        from accelerate import init_empty_weights
        with init_empty_weights():
            skeleton = AutoModel.from_config(cfg, trust_remote_code=True)
        top = [n for n, _ in skeleton.named_children()]
        skip = [n for n in top if n != 'model']
        del skeleton
    except Exception as e:
        print('Détection de la tête impossible (%s) : liste par défaut' % type(e).__name__)
        top, skip = [], ['score', 'lm_head', 'classifier', 'value_head']
    print('Modules de premier niveau :', top, '| non compressés :', skip)
    bnb8 = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    pmodel = AutoModel.from_pretrained(PRM, device_map={'': 0}, quantization_config=bnb8,
                                       torch_dtype=torch.float16, trust_remote_code=True).eval()
    print('Critic chargé sur GPU 0 en %.0f s | classe : %s | VRAM %.1f Go' %
          (time.time() - t0, type(pmodel).__name__, torch.cuda.memory_allocated(0)/1e9))

    SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
    SEP = '<extra_0>'
    SEP_ID = ptok.encode(SEP)[0]
    MAX_TOK = 3800

    def prm_scores(question, steps):
        """Probabilité que chaque étape soit correcte (liste), ou None si la séquence est trop longue."""
        resp = SEP.join(steps) + SEP
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question},
                    {'role': 'assistant', 'content': resp}]
        conv = ptok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        ids = ptok.encode(conv, return_tensors='pt')
        if ids.shape[1] > MAX_TOK:
            return None
        ids = ids.to(pmodel.device)
        with torch.no_grad():
            out = pmodel(input_ids=ids)
        logits = out[0] if isinstance(out, (tuple, list)) else getattr(out, 'logits', out[0])
        probs = torch.softmax(logits.float(), dim=-1)[0]
        mask = (ids[0] == SEP_ID)
        return probs[mask][:, 1].tolist()

    good = prm_scores("What is 12 * 13?", ["We compute 12 * 13 = 12 * 10 + 12 * 3 = 120 + 36 = 156.", "The answer is $\\boxed{156}$."])
    bad = prm_scores("What is 12 * 13?", ["We compute 12 * 13 = 12 * 10 + 12 * 3 = 120 + 26 = 146.", "The answer is $\\boxed{146}$."])
    print('juste :', [round(x, 3) for x in good], '| faux :', [round(x, 3) for x in bad])
    assert good is not None and bad is not None and len(good) == 2 and len(bad) == 2, "Séparateur non reconnu"
    assert all(math.isfinite(x) for x in good + bad), "Scores non finis (NaN)"
    assert min(good) > min(bad), "Le Critic ne distingue pas juste/faux : ne pas continuer, envoyer cette sortie"
    print('Test de bon sens du Critic : OK')

    QNAME = CONFIG['meta_agent']
    def load_qwen():
        """Charge le Meta-Agent sur GPU 0 (idempotent). Il est libéré pendant la génération du Solver pour éviter le manque de mémoire."""
        global qtok, qmodel
        if 'qmodel' in globals(): return
        t0 = time.time()
        qtok = AutoTokenizer.from_pretrained(QNAME); qtok.padding_side = 'left'
        qmodel = AutoModelForCausalLM.from_pretrained(QNAME, quantization_config=bnb, device_map={'': 0}).eval()
        print('Meta-Agent chargé en %.0f s | VRAM GPU0 %.1f Go' % (time.time() - t0, torch.cuda.memory_allocated(0) / 1e9), flush=True)

    def qwen_generate(user_msgs, system, max_new):
        texts = [qtok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': m}],
                                          tokenize=False, add_generation_prompt=True) for m in user_msgs]
        enc = qtok(texts, return_tensors='pt', padding=True, return_token_type_ids=False).to(qmodel.device)
        plen = enc['input_ids'].shape[1]
        with torch.no_grad():
            out = qmodel.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=qtok.pad_token_id)
        return [qtok.decode(o[plen:], skip_special_tokens=True) for o in out]

    def free_meta():
        import gc
        for n in ('qmodel', 'qtok'):
            if n in globals(): del globals()[n]
        gc.collect(); torch.cuda.empty_cache()
        print('Meta-Agent libéré | VRAM GPU0 %.1f Go' % (torch.cuda.memory_allocated(0) / 1e9), flush=True)

    load_qwen()
    _t = qwen_generate(["Say OK."], "You are concise.", 8)[0]
    assert len(_t.strip()) > 0, "Le Meta-Agent ne produit rien"
    print("Test du Meta-Agent :", repr(_t), flush=True)


# ===== Outils de génération (notebook figé) =====
import subprocess, tempfile, resource, ast
PAL_TASK = ("\n\nWrite a Python program that solves this problem. Use only the standard library and sympy. "
            "The program must compute the answer by calculation (do not hardcode a result worked out by hand) "
            "and print ONLY the final answer on the last line, as a number, a fraction such as 3/5, "
            "or a simplified exact expression such as sqrt(3)/9. Return exactly one ```python code block.")
FORBIDDEN = re.compile(r'\b(import\s+(os|sys|subprocess|socket|shutil|requests|urllib|ctypes|multiprocessing|threading)|'
                       r'from\s+(os|sys|subprocess|socket|shutil|requests|urllib|ctypes)\b|__import__|eval\s*\(|exec\s*\(|'
                       r'open\s*\(|input\s*\()')

def extract_code(text):
    m = re.search(r'```(?:python|py)\s*\n(.*?)```', text, re.S)
    if m: return m.group(1)
    m = re.search(r'```\s*\n(.*?)```', text, re.S)
    if m: return m.group(1)
    m = re.search(r'```(?:python|py)\s*\n(.*)$', text, re.S)
    if m: return m.group(1)
    lines = text.strip().split('\n')
    while lines:
        try:
            ast.parse('\n'.join(lines)); return '\n'.join(lines)
        except SyntaxError:
            lines.pop()
    return None

def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (3*1024**3, 3*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))

_LAUNCH = ('import resource, runpy, sys; '
           'resource.setrlimit(resource.RLIMIT_AS, (3*1024**3, 3*1024**3)); '
           'resource.setrlimit(resource.RLIMIT_CPU, (8, 8)); '
           'p = sys.argv[1]; sys.argv = [p]; runpy.run_path(p, run_name="__main__")')

def run_code(src, timeout=5):
    if src is None: return {'status': 'no_code', 'answer': None, 'stderr': ''}
    if FORBIDDEN.search(src): return {'status': 'blocked', 'answer': None, 'stderr': 'forbidden construct'}
    with tempfile.TemporaryDirectory() as d:
        pth = os.path.join(d, 'prog.py'); open(pth, 'w').write(src)
        try:
            cp = subprocess.run([sys.executable, '-I', '-c', _LAUNCH, pth], capture_output=True, text=True, timeout=timeout, cwd=d, stdin=subprocess.DEVNULL, start_new_session=True)
        except subprocess.TimeoutExpired:
            return {'status': 'timeout', 'answer': None, 'stderr': ''}
    lines = [l.strip() for l in cp.stdout.strip().split('\n') if l.strip()]
    if cp.returncode != 0 or not lines:
        return {'status': 'error' if cp.returncode != 0 else 'no_output', 'answer': None, 'stderr': cp.stderr[-300:]}
    ans = lines[-1][:200]
    m = re.match(r'^[A-Za-z][A-Za-z ]{0,30}[:=]\s*(.+)$', ans)
    if m: ans = m.group(1).strip()
    return {'status': 'ok', 'answer': ans, 'stderr': cp.stderr[-300:]}

assert run_code("print(2+3)")['answer'] == '5'
assert run_code("import os\nprint(1)")['status'] == 'blocked'
assert extract_code(' x = 1\nprint(x)\nVoici la réponse.') == 'x = 1\nprint(x)'

def _decode(out, plen, n_rows, per):
    res = []
    for i in range(n_rows):
        row = []
        for j in range(per):
            ids = out[i*per + j, plen:].tolist(); ended = tok.eos_token_id in ids
            n = ids.index(tok.eos_token_id) if ended else len(ids)
            row.append({'text': tok.decode(ids[:n], skip_special_tokens=True), 'n_tokens': n, 'hit_limit': not ended})
        res.append(row)
    return res

def _generate(msgs, max_new, sampled, seed, n=None):
    n = n or CONFIG['K']
    prompts = [build_user(m) for m in msgs]
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False, return_token_type_ids=False).to(model.device)
    plen = enc['input_ids'].shape[1]
    max_new = max(16, min(max_new, CTX - plen))
    kw = dict(do_sample=True, temperature=CONFIG['temp'], top_p=CONFIG['top_p'], num_return_sequences=n) if sampled else dict(do_sample=False)
    if sampled: torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **kw)
    return _decode(out, plen, len(msgs), n if sampled else 1)

import gc
def _cleanup():
    gc.collect(); torch.cuda.empty_cache()

def _safe(msgs, max_new, sampled, seed, n=None):
    """Génération robuste à la mémoire. Le repli est exécuté HORS du bloc except : sinon la trace de l'exception
    garde en mémoire le cache de la tentative échouée et le repli échoue aussi (cause de l'erreur du 13/10)."""
    try:
        return _generate(msgs, max_new, sampled, seed, n)
    except torch.cuda.OutOfMemoryError:
        pass
    _cleanup(); res = []
    for k, m in enumerate(msgs):               # repli 1 : un problème à la fois
        try:
            res += _generate([m], max_new, sampled, seed + 100 + k, n)
            continue
        except torch.cuda.OutOfMemoryError:
            pass
        _cleanup()                              # repli 2 : un échantillon à la fois
        res.append([_generate([m], max_new, True, seed + 200 + 10 * k + j, n=1)[0][0] for j in range(n or CONFIG['K'])])
        _cleanup()
    return res

def gen_greedy(kind, problems):
    """Un candidat glouton par problème : liste de dicts."""
    msgs = [p + (SUFFIX if kind == 'text' else PAL_TASK) for p in problems]
    mx = CONFIG['max_new_text_greedy'] if kind == 'text' else CONFIG['max_new_code_greedy']
    return [r[0] for r in _safe(msgs, mx, False, 0)]

def gen_sample(kind, problems, seed):
    """K candidats échantillonnés par problème : liste (par problème) de listes de dicts."""
    msgs = [p + (SUFFIX if kind == 'text' else PAL_TASK) for p in problems]
    mx = CONFIG['max_new_text_sampled'] if kind == 'text' else CONFIG['max_new_code_sampled']
    return _safe(msgs, mx, True, seed)
print('Outils de génération prêts.')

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

# ===== Meta-Agent : prompts, filtre anti-fuite (notebook figé) =====
import re, json
META_SYS = ("You are the Meta-Agent, the supervisor of a team of math solvers. You NEVER solve the problem and NEVER "
            "compute numerical results. You read a problem and write a short briefing that tells the solvers how to attack it.")
META_USER = """Problem:
{q}

Write a briefing as one JSON object with exactly these keys:
- "problem_type": one of ["arithmetic word problem", "ratio or percent", "algebra", "geometry", "counting or probability", "number theory", "calculus or analysis", "linear algebra", "sequences or series", "other"]
- "goal": what quantity is asked for, with its unit
- "known": list of the given facts, copied from the statement, without computing anything
- "strategy": list of 3 to 5 short steps describing the METHOD to follow, with no numerical results
- "pitfalls": list of up to 3 specific traps for THIS problem (for example unit conversion, off-by-one, a hidden condition)
- "check": one sanity check the solvers can apply to their final answer
Do not write any number that is not written in the problem. Output only the JSON object."""
STRICT = "\nIMPORTANT: your previous briefing contained numbers that are not in the problem. Rewrite it with NO computed numbers at all."

GENERIC = {"problem_type": "unspecified", "goal": "the quantity asked in the question",
           "known": ["the facts given in the statement"],
           "strategy": ["Restate the question and identify the unknown quantities.", "Set up the relations between the quantities.",
                        "Solve step by step, keeping exact values when possible.", "State the final answer clearly."],
           "pitfalls": ["unit conversions", "conditions hidden in the wording"], "check": "substitute the answer back into the statement"}

NUM = re.compile(r'\d+(?:[.,]\d+)*')
def _nums(s):
    return {x.replace(',', '').rstrip('.') for x in NUM.findall(s)}

def parse_brief(raw):
    m = re.search(r'\{.*\}', raw, re.S)
    if not m: return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(d, dict): return None
    out = {}
    out['problem_type'] = str(d.get('problem_type', 'other'))[:60]
    out['goal'] = str(d.get('goal', ''))[:200]
    for k, cap in (('known', 6), ('strategy', 5), ('pitfalls', 3)):
        v = d.get(k, [])
        out[k] = [str(x)[:220] for x in v][:cap] if isinstance(v, list) else []
    out['check'] = str(d.get('check', ''))[:200]
    return out if out['strategy'] else None

def leaks(brief, problem):
    """Éléments du briefing contenant un nombre absent de l'énoncé (fuite possible d'un résultat)."""
    allowed = _nums(problem)
    bad = []
    for k in ('goal', 'check'):
        if _nums(brief[k]) - allowed: bad.append(k)
    for k in ('strategy', 'pitfalls', 'known'):
        for i, s in enumerate(brief[k]):
            if _nums(s) - allowed: bad.append((k, i))
    return bad

def drop_leaks(brief, problem):
    allowed = _nums(problem); b = dict(brief)
    for k in ('goal', 'check'):
        if _nums(b[k]) - allowed: b[k] = ''
    for k in ('strategy', 'pitfalls', 'known'):
        b[k] = [s for s in b[k] if not (_nums(s) - allowed)]
    if not b['strategy']: b['strategy'] = GENERIC['strategy']
    return b

def render(b):
    lines = ["Supervisor's briefing (use it as guidance; do your own calculations):", "- Type: " + b['problem_type']]
    if b['goal']: lines.append("- Goal: " + b['goal'])
    if b['known']: lines.append("- Known: " + "; ".join(b['known']))
    lines.append("- Suggested method: " + " ".join("%d) %s" % (i + 1, s) for i, s in enumerate(b['strategy'])))
    if b['pitfalls']: lines.append("- Watch out: " + "; ".join(b['pitfalls']))
    if b['check']: lines.append("- Final check: " + b['check'])
    return "\n".join(lines)

def make_briefs(problems, gen=None):
    """Meta-Agent : un briefing par problème + statistiques de contrôle de fuite. gen(user_msgs) -> textes."""
    gen = gen or (lambda msgs: qwen_generate(msgs, META_SYS, CONFIG['meta_max_new']))
    raws = gen([META_USER.format(q=q) for q in problems])
    briefs, stats = [], []
    retry = []
    for i, (q, r) in enumerate(zip(problems, raws)):
        b = parse_brief(r)
        briefs.append(b); stats.append({'parsed': b is not None, 'leak_first': bool(b and leaks(b, q)), 'retried': False, 'dropped': False, 'fallback': b is None})
        if b is None or leaks(b, q): retry.append(i)
    if retry:
        raws2 = gen([META_USER.format(q=problems[i]) + STRICT for i in retry])
        for i, r in zip(retry, raws2):
            b2 = parse_brief(r); stats[i]['retried'] = True
            if b2 is not None and not leaks(b2, problems[i]):
                briefs[i] = b2; stats[i]['fallback'] = False
            elif b2 is not None:
                briefs[i] = drop_leaks(b2, problems[i]); stats[i]['dropped'] = True; stats[i]['fallback'] = False
            elif briefs[i] is not None:
                briefs[i] = drop_leaks(briefs[i], problems[i]); stats[i]['dropped'] = True
    for i in range(len(briefs)):
        if briefs[i] is None:
            briefs[i] = dict(GENERIC); stats[i]['fallback'] = True
        assert not leaks(briefs[i], problems[i]), "Fuite résiduelle"
    return briefs, stats
print('Meta-Agent (prompts, filtre anti-fuite) prêt.')

def _close(t):
    """Ferme les crochets et accolades ouverts d'un JSON tronqué (en respectant les chaînes)."""
    st, instr, esc = [], False, False
    for ch in t:
        if instr:
            if esc: esc = False
            elif ch == '\\': esc = True
            elif ch == '"': instr = False
        elif ch == '"': instr = True
        elif ch in '{[': st.append('}' if ch == '{' else ']')
        elif ch in '}]' and st: st.pop()
    return t + ('"' if instr else '') + ''.join(reversed(st))

def tolerant_json(raw):
    """Extrait un objet JSON d'une sortie imparfaite : balises de code, texte autour, virgules finales, sortie tronquée."""
    s = raw.strip().replace('```json', '').replace('```', '')
    i = s.find('{')
    if i < 0: return None
    s = s[i:]
    fix = lambda t: re.sub(r',\s*([}\]])', r'\1', t)
    cands = []
    if '}' in s: cands.append(s[:s.rfind('}') + 1])
    cands.append(s)
    for t in cands:
        for u in (t, fix(t)):
            try:
                d = json.loads(u)
                if isinstance(d, dict): return d
            except Exception: pass
    cuts = [m.start() for m in re.finditer(r'[,\]"}]', s)][::-1][:80]
    for c in [len(s)] + cuts:
        t = s[:c] if c == len(s) else s[:c + 1] if s[c] in ']}"' else s[:c]
        for u in (_close(t), fix(_close(t))):
            try:
                d = json.loads(u)
                if isinstance(d, dict): return d
            except Exception: pass
    return None

def parse_brief(raw):
    d = tolerant_json(raw)
    if not isinstance(d, dict): return None
    out = {'problem_type': str(d.get('problem_type', 'other'))[:60], 'goal': str(d.get('goal', ''))[:200]}
    for k, cap in (('known', 6), ('strategy', 5), ('pitfalls', 3)):
        v = d.get(k, [])
        out[k] = [str(x)[:220] for x in v][:cap] if isinstance(v, list) else []
    out['check'] = str(d.get('check', ''))[:200]
    return out if out['strategy'] else None
print('Lecture tolérante des briefings prête.')

REVISION_USER = """Problem:
{q}

Earlier briefing: {prev}

The solvers produced these different final answers (answer: number of attempts): {answers}
You do not know which one is right and you must NOT solve the problem, compute anything, or choose an answer.
Write a REVISED briefing as one JSON object with exactly these keys:
- "problem_type": one of ["arithmetic word problem", "ratio or percent", "algebra", "geometry", "counting or probability", "number theory", "calculus or analysis", "linear algebra", "sequences or series", "other"]
- "goal": what quantity is asked for, with its unit
- "known": list of the given facts, copied from the statement
- "strategy": list of 3 to 5 short steps describing the METHOD, with attention to the point where the answers above could diverge
- "pitfalls": the most likely sources of the disagreement (an ambiguous reading, a unit, an off-by-one, a missed condition, a step that may be wrongly added or skipped)
- "check": a test that would tell the answers apart
Do not write any number that is not in the problem or in the answers listed above. Output only the JSON object."""
NO_PREV = "(none: the solvers only received the problem statement and the instruction to reason step by step)"

def make_revisions(items, gen=None):
    """items : liste de (énoncé, {réponse: effectif}). Retourne (briefings, statistiques). Aucune référence n'est transmise.
    Nombres autorisés : ceux de l'énoncé et ceux des réponses candidates (issues du système)."""
    gen = gen or (lambda msgs: qwen_generate(msgs, META_SYS, CONFIG['meta_max_new']))
    fmt = lambda q, ans: REVISION_USER.format(q=q, prev=NO_PREV, answers='; '.join('%s: %d' % (a, n) for a, n in ans.items()))
    allowed = [q + ' ' + ' '.join(ans) for q, ans in items]
    raws = gen([fmt(q, a) for q, a in items])
    briefs, stats, retry = [], [], []
    for i, r in enumerate(raws):
        b = parse_brief(r); briefs.append(b)
        stats.append({'parsed': b is not None, 'leak_first': bool(b and leaks(b, allowed[i])), 'retried': False, 'dropped': False, 'fallback': b is None})
        if b is None or leaks(b, allowed[i]): retry.append(i)
    if retry:
        raws2 = gen([fmt(*items[i]) + STRICT for i in retry])
        for i, r in zip(retry, raws2):
            b2 = parse_brief(r); stats[i]['retried'] = True
            if b2 is not None and not leaks(b2, allowed[i]):
                briefs[i] = b2; stats[i]['fallback'] = False
            elif b2 is not None:
                briefs[i] = drop_leaks(b2, allowed[i]); stats[i]['dropped'] = True; stats[i]['fallback'] = False
            elif briefs[i] is not None:
                briefs[i] = drop_leaks(briefs[i], allowed[i]); stats[i]['dropped'] = True
    for i in range(len(briefs)):
        if briefs[i] is None:
            briefs[i] = dict(GENERIC); stats[i]['fallback'] = True
        assert not leaks(briefs[i], allowed[i]), "Fuite résiduelle"
    return briefs, stats
print("Arbitrage (prompt de révision, filtre anti-fuite) prêt.")

# ===== Vote, consensus (notebook figé) =====
from collections import defaultdict
from guard import guarded, HITS as GUARD_HITS
_m1 = lambda a, b: bool((guarded(v2.answers_match_v2, a, b) or (False,))[0])
match = lambda a, b: _m1(a, b) or _m1(b, a)

def split_steps(text, maxsteps=CONFIG['max_steps']):
    steps = [s.strip() for s in re.split(r'\n\s*\n', text.strip()) if s.strip()]
    steps = [s.replace(SEP, '') for s in steps]
    if len(steps) > maxsteps:
        steps = steps[:maxsteps - 1] + ['\n\n'.join(steps[maxsteps - 1:])]
    return steps or [text.strip() or '(vide)']

def candidate_steps(c):
    if c['s'][0] == 'T':
        return split_steps(c['t'])
    return ['I will solve this problem with a short Python program.',
            '```python\n' + c['t'].strip() + '\n```',
            'The program prints %s, so the final answer is $\\boxed{%s}$.' % (c['a'], c['a'])]

def make_cand(label, info, kind):
    if kind == 'text':
        a = v2.extract_final_answer_with_source(info['text'])[0]
        return {'s': label, 'a': a, 't': info['text'], 'n_tokens': info['n_tokens'], 'hit_limit': info['hit_limit']}
    code = extract_code(info['text']); ex = run_code(code)
    return {'s': label, 'a': ex['answer'], 't': code or '', 'status': ex['status'], 'n_tokens': info['n_tokens'], 'hit_limit': info['hit_limit']}

def cluster(cands):
    reps, cid = [], []
    for c in cands:
        a = c['a']
        if a is None or str(a).strip() == '': cid.append(-1); continue
        for k, r in enumerate(reps):
            if match(a, r): cid.append(k); break
        else:
            reps.append(a); cid.append(len(reps) - 1)
    return cid, reps

def score_cands(question, cands, scorer):
    for c in cands:
        if c['a'] is None or str(c['a']).strip() == '' or not c['t']:
            c['min'] = None; continue
        sc = scorer(question, candidate_steps(c))
        if sc: c.update(min=min(sc), last=sc[-1], mean=sum(sc)/len(sc), n_steps=len(sc))
        else: c.update(min=None, too_long=True)

def wvote(cands, key='min'):
    """Vote pondéré par la note du Critic ; égalité : premier candidat dans l'ordre. Retourne la réponse représentante."""
    cid, reps = cluster(cands); tot = defaultdict(float)
    for c, cl in zip(cands, cid):
        if cl >= 0: tot[cl] += (c.get(key) or 0.0)
    if not tot: return None
    return reps[max(tot, key=lambda k: (tot[k], -k))]

def vote_share(cands):
    """Consensus : part des candidats (réponse présente ou non) dans la classe de réponse la plus fréquente."""
    cid, _ = cluster(cands)
    v = [c for c in cid if c >= 0]
    return max(v.count(k) for k in set(v)) / len(cands) if v else 0.0

def answer_counts(cands):
    cid, reps = cluster(cands)
    return {reps[k]: sum(1 for c in cid if c == k) for k in range(len(reps))}

print('Aides de vote et de génération prêtes.')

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
