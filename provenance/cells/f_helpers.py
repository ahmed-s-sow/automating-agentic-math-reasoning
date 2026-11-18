from collections import defaultdict
match = lambda a, b: v2.answers_match_v2(a, b)[0] or v2.answers_match_v2(b, a)[0]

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
