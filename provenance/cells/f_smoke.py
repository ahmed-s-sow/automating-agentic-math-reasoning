SMOKE = '/kaggle/working/smoke_final.json'
if os.path.exists(SMOKE): os.remove(SMOKE)
# share_below=1.01 force M3 sur les 2 problèmes du test, pour vérifier tout le trajet (chargement et libération du Meta-Agent compris)
sm = run_group('g1', SMOKE, limit=2, share_below=1.01)
for k in list(sm['b1']):
    print('\n==', k, '| consensus après M2 : %.0f %%' % (100 * vote_share(pool_of(k, sm['pool'][k]))), '| stats M2 :', sm['b1'][k]['stats'])
    print(render(sm['b1'][k]['brief']))
    print('candidats M2 :', [(c['s'], c['a'], None if c.get('min') is None else round(c['min'], 2)) for c in sm['pool'][k]])
    print('briefing M3 :', sm['b4'][k]['stats']); print(render(sm['b4'][k]['brief']))
    print('candidats M3 :', [(c['s'], c['a'], None if c.get('min') is None else round(c['min'], 2)) for c in sm['rows'][k]['cands_m4']])
assert all(len(v) == 8 for v in sm['pool'].values()), "8 candidats attendus"
assert all([c['s'] for c in r['cands_m4']] == ['C5', 'C6', 'T5', 'T6'] for r in sm['rows'].values())
assert any(c.get('min') is not None for v in sm['pool'].values() for c in v), "Aucune note du Critic"
assert 'qmodel' not in globals(), "Meta-Agent non libéré"
print('\nTEST RAPIDE : OK')
