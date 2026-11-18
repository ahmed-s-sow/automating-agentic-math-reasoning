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

def run_code(src, timeout=5):
    if src is None: return {'status': 'no_code', 'answer': None, 'stderr': ''}
    if FORBIDDEN.search(src): return {'status': 'blocked', 'answer': None, 'stderr': 'forbidden construct'}
    with tempfile.TemporaryDirectory() as d:
        pth = os.path.join(d, 'prog.py'); open(pth, 'w').write(src)
        try:
            cp = subprocess.run([sys.executable, '-I', pth], capture_output=True, text=True, timeout=timeout, cwd=d, preexec_fn=_limits)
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
