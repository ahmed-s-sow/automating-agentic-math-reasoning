import hashlib, json
CONFIG = {
    'meta_agent': 'Qwen/Qwen2.5-7B-Instruct', 'meta_quant': 'nf4-4bit', 'meta_max_new': 900, 'batch_meta': 4,
    'solver': 'deepseek-ai/deepseek-math-7b-instruct', 'critic': 'Qwen/Qwen2.5-Math-PRM-7B', 'transformers': '4.46.3',
    'theta': 0.3, 'K': 4, 'temp': 0.7, 'top_p': 0.95,
    'max_new_text_sampled': 1200, 'max_new_code_sampled': 600,
    'ppb_sampled': {'text': 2, 'code': 4}, 'seed0': 15000, 'prm_max_tok': 3800, 'max_steps': 40,
    'share_below': 0.6, 'n_new': {'text': 2, 'code': 2},
    'pool_order': ['T0', 'C0', 'C1', 'T1', 'C2', 'T2', 'C3', 'T3', 'C4', 'T4'],
    'selector': 'weighted_vote_prm_min', 'matcher': 'v2.0', 'lemma_reference_pct': 71.4,
    'groups': {'g1': ['gsm8k', 'math'], 'g2': ['svamp', 'asdiv', 'mawps'], 'g3': ['mathematics', 'college_math']},
    'data_sha256': '__DATA_SHA__', 'baseline_sha256': '__BASE_SHA__',
    'lemma_deepseekmath': {
        'lemma_88.9k': {'gsm8k': 80.4, 'math': 50.6, 'asdiv': 89.8, 'mathematics': 61.6, 'mawps': 90.9, 'svamp': 81.6, 'college_math': 35.6, 'avg': 70.1},
        'lemma_metamath_403.6k': {'gsm8k': 83.0, 'math': 51.7, 'asdiv': 90.4, 'mathematics': 65.8, 'mawps': 91.9, 'svamp': 82.1, 'college_math': 35.2, 'avg': 71.4}},
    'system': 'meta-prompting complet : M1 (routage : arrêt, T0/C0 de la base) + M2 (briefing initial) + M3 (arbitrage si consensus < 0,6)',
}
CONFIG_SHA = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()
print('Empreinte de la configuration gelée :', CONFIG_SHA)
assert CONFIG_SHA == "__CONFIG_SHA__", "Configuration modifiée : arrêter"
assert transformers.__version__ == CONFIG['transformers']
