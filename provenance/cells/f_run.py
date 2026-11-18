# ===== PARAMÈTRE À CHOISIR POUR CETTE SESSION =====
# Un groupe par session (reprise automatique) : 'g1' = GSM8K + MATH ; 'g2' = SVAMP + ASDiv + MAWPS ; 'g3' = Mathematics + College Math.
GROUP = 'g1'   # 'g1', 'g2' ou 'g3' ; None = ne rien lancer (seul le test rapide de la section 12 est exécuté)
if GROUP:
    OUT_PATH = '/kaggle/working/final_%s.json' % GROUP
    STATE = run_group(GROUP, OUT_PATH)
else:
    print('Aucun groupe lancé (GROUP = None).')
