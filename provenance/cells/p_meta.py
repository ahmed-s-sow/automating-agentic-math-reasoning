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
