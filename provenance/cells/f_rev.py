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
