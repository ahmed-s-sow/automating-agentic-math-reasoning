# Architecture multi-agents à méta-prompting — exécution sur le HPCC (MSU ICER)

Même pipeline que le notebook Kaggle figé (`provenance/meta700_kaggle.ipynb`, v1) :
M1 (routage, θ = 0,3) → M2 (briefing initial, 4 textes + 4 programmes) → M3 (arbitrage si consensus < 0,6, 2 + 2 candidats).
Seule différence technique : les trois modèles sont sur **un seul GPU** (H200 ou A100 80 Go) au lieu de deux T4.

## Contenu
| Dossier | Rôle |
|---|---|
| `config/meta_full.json` | configuration figée (tous les paramètres) |
| `src/meta_system.py` | le système (généré par `build_system.py` à partir des cellules du notebook, `provenance/cells`) |
| `src/matching/` | comparateur de réponses v2 (figé) |
| `scripts/run_meta.py` | calcul (ne lit jamais la réponse de référence), reprise automatique |
| `scripts/evaluate.py` | notation, intervalles de Wilson, comparaison avec LEMMA |
| `slurm/run_meta.sbatch` | lancement par lots |
| `data/sample700/` | les 700 problèmes (100 par jeu) |
| `tests/test_offline.py` | test sans GPU (`META_FAKE=1`) |

## Utilisation
```bash
source /mnt/scratch/$USER/meta_project/setup_env.sh
cd /mnt/scratch/$USER/meta_project/code
python scripts/run_meta.py --data data/sample700 --datasets gsm8k --limit 2 --out runs/smoke    # test
sbatch --array=0-3 slurm/run_meta.sbatch data/sample700 runs/sample700                          # 4 parts
python scripts/evaluate.py --data data/sample700 --runs runs/sample700
```
Format des données : `<jeu>.json` = liste de `{"idx", "question", "reference_answer"}`.

## GitHub
Le `.gitignore` exclut modèles, environnement, résultats (`runs/`) et journaux.
