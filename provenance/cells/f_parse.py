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
