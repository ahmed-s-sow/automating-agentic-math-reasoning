import glob, math as _m
from scipy.stats import binomtest
# --- références : lues ICI seulement (jamais par la génération), après vérification que les énoncés du Dataset sont identiques
_norm = lambda q: ' '.join(q.split())
REF = {}
for _p in glob.glob('/kaggle/input/**/*_sample.json', recursive=True):
    _stem = os.path.basename(_p)[:-len('_sample.json')]
    if _stem in STEMS:
        for _it in json.load(open(_p, encoding='utf-8')):
            _k = _stem + '|' + str(_it['idx'])
            assert _k in QTEXT and _norm(_it['question']) == _norm(QTEXT[_k]), "Énoncé différent du test de base : " + _k
            REF[_k] = _it['reference_answer']
assert len(REF) == 700, "Dataset des 700 problèmes absent ou incomplet (Add Data) : %d références trouvées" % len(REF)
FILES = sorted(glob.glob('/kaggle/working/final_g*.json') + glob.glob('/kaggle/input/**/final_g*.json', recursive=True))
STS = {}
for f in FILES:
    s = json.load(open(f, encoding='utf-8'))
    g_ = s['meta'].get('group'); nfull = sum(1 for k in FULLKEYS if k.split('|')[0] in CONFIG['groups'].get(g_, []))
    if s['meta'].get('finished') and 'smoke' not in f and len(s['pool']) == nfull: STS[g_] = s
    else: print('Fichier ignoré (incomplet ou test) :', f, '| problèmes au budget complet traités : %d/%d' % (len(s['pool']), nfull))
def _report():
    done_ds = [d for g in sorted(STS) for d in CONFIG['groups'][g]]
    isok = lambda k, a: bool(a is not None and v2.answers_match_v2(a, REF[k])[0])
    def wilson(c, n, z=1.96):
        if n == 0: return (0.0, 0.0)
        p = c / n; d = 1 + z * z / n
        m = (p + z * z / (2 * n)) / d; h = z * _m.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return (100 * (m - h), 100 * (m + h))
    KEYS = [k for k in sorted(BASEL, key=lambda k: GI[k]) if k.split('|')[0] in done_ds]
    SYS, M1ONLY, BASE_OK = {}, {}, {}
    for k in KEYS:
        BASE_OK[k] = isok(k, BASEL[k]['final'])
        if BASEL[k]['decision'] != 'FULL':
            a = base_pair(k)[0]['a']; SYS[k] = M1ONLY[k] = isok(k, a); continue
        st = STS[[g for g in STS if k.split('|')[0] in CONFIG['groups'][g]][0]]
        p = pool_of(k, st['pool'][k]); M1ONLY[k] = isok(k, wvote(p))
        SYS[k] = isok(k, wvote(p + st['rows'][k]['cands_m4'])) if k in st['rows'] else M1ONLY[k]
    def mcn(x, y, ks):
        b = sum(x[k] and not y[k] for k in ks); c = sum(y[k] and not x[k] for k in ks)
        return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)
    print('===== RAPPORT : META-PROMPTING COMPLET SUR LES PROBLÈMES FRAIS =====')
    print('Groupes terminés :', sorted(STS), '| jeux :', done_ds, '| problèmes :', len(KEYS))
    LA, LB = CONFIG['lemma_deepseekmath']['lemma_88.9k'], CONFIG['lemma_deepseekmath']['lemma_metamath_403.6k']
    print('\n%-13s %4s | %-22s | %-8s | %-8s | %-9s | %-9s | %s' % ('Jeu', 'n', 'Système (meta, IC95)', 'M2 seul', 'Base', 'LEMMA 89k', 'LEMMA+MM', 'borne basse > LEMMA+MM ?'))
    for ds in done_ds:
        ks = [k for k in KEYS if k.startswith(ds + '|')]; n = len(ks); c = sum(SYS[k] for k in ks); lo, hi = wilson(c, n)
        print('%-13s %4d | %5.1f %% [%4.1f ; %4.1f]  | %5.1f %%  | %5.1f %%  | %5.1f %%   | %5.1f %%   | %s' % (ds, n, 100 * c / n, lo, hi, 100 * sum(M1ONLY[k] for k in ks) / n, 100 * sum(BASE_OK[k] for k in ks) / n, LA[ds], LB[ds], 'oui' if lo > LB[ds] else ('non (système au-dessus, IC chevauche)' if 100 * c / n > LB[ds] else 'non (système en dessous)')))
    n = len(KEYS); c = sum(SYS.values()); lo, hi = wilson(c, n)
    full = len(done_ds) == 7
    LAv = sum(LA[d] for d in done_ds) / len(done_ds); LBv = sum(LB[d] for d in done_ds) / len(done_ds)
    mean_sys = sum(100 * sum(SYS[k] for k in KEYS if k.startswith(d + '|')) / sum(1 for k in KEYS if k.startswith(d + '|')) for d in done_ds) / len(done_ds)
    print('%-13s %4d | %5.1f %% [%4.1f ; %4.1f]  | %5.1f %%  | %5.1f %%  | %5.1f %%   | %5.1f %%' % ('MOYENNE', n, mean_sys, lo, hi, 100 * sum(M1ONLY.values()) / n, 100 * sum(BASE_OK.values()) / n, LAv, LBv))
    L = CONFIG['lemma_reference_pct']
    print('\nCRITÈRE PRIMAIRE (valable si les 7 jeux sont terminés : %s) : borne basse Wilson > %.1f %% (LEMMA avec MetaMath) -> %s | binomial unilatéral : p = %.3g' % (
        'oui' if full else 'NON, partiel', L, 'ATTEINT' if lo > L else 'NON ATTEINT', binomtest(c, n, L / 100, alternative='greater').pvalue))
    print('Complément : contre LEMMA 88,9k exemples (70,1 %%) -> borne basse > 70,1 : %s | p = %.3g' % ('oui' if lo > 70.1 else 'non', binomtest(c, n, 0.701, alternative='greater').pvalue))
    b, c2, p = mcn(SYS, BASE_OK, KEYS)
    print('SECONDAIRE  système meta contre base (sans briefing) : %d gagnés, %d perdus, McNemar exact p = %.4f | base %d/%d' % (b, c2, p, sum(BASE_OK.values()), n))
    b, c2, p = mcn(M1ONLY, BASE_OK, KEYS)
    print('            M2 seul (avant M3) contre base          : %d gagnés, %d perdus, p = %.4f' % (b, c2, p))
    b, c2, p = mcn(SYS, M1ONLY, KEYS)
    print('            M3 : système final contre M2 seul       : %d gagnés, %d perdus, p = %.4f' % (b, c2, p))
    fk = [k for k in KEYS if BASEL[k]['decision'] == 'FULL']
    print('Sur les %d problèmes au budget complet : système %d | M2 seul %d | base %d' % (len(fk), sum(SYS[k] for k in fk), sum(M1ONLY[k] for k in fk), sum(BASE_OK[k] for k in fk)))
    s1 = [st['b1'][k]['stats'] for st in STS.values() for k in st['b1']]; s4 = [st['b4'][k]['stats'] for st in STS.values() for k in st['b4']]
    tot = lambda s, key: sum(x[key] for x in s)
    print('Meta-Agent M2 (briefing initial) : %d briefings | non analysables %d | fuite au 1er essai %d | éléments supprimés %d | repli générique %d' % (len(s1), sum(not x['parsed'] for x in s1), tot(s1, 'leak_first'), tot(s1, 'dropped'), tot(s1, 'fallback')))
    print('Meta-Agent M3 (arbitrage) : %d briefings | non analysables %d | fuite au 1er essai %d | éléments supprimés %d | repli générique %d' % (len(s4), sum(not x['parsed'] for x in s4), tot(s4, 'leak_first'), tot(s4, 'dropped'), tot(s4, 'fallback')))
    print('\nRègle de lecture fixée avant le calcul : (1) primaire = borne basse > 71,4 % ; (2) le méta-prompting « apporte » seulement si système meta > base avec McNemar p < 0,05. Pas de témoin générique : un gain ne prouverait pas que le contenu des briefings en est la cause.')

if STS:
    _report()
else:
    print('Aucun groupe terminé : pas de rapport (normal si seul le test rapide a été exécuté).')
