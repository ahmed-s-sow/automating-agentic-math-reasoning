import gc
# Libère une éventuelle copie précédente du Critic (ré-exécution de la cellule)
for _n in ('pmodel', 'skeleton'):
    if _n in globals():
        del globals()[_n]
gc.collect(); torch.cuda.empty_cache()
assert torch.cuda.memory_allocated(1) < 1e9, "GPU 1 encore occupé : Run > Restart session, puis relancer les sections 1 à 4"
from transformers import AutoTokenizer, AutoModel, AutoConfig
PRM = 'Qwen/Qwen2.5-Math-PRM-7B'
t0 = time.time()
ptok = AutoTokenizer.from_pretrained(PRM, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(PRM, trust_remote_code=True)
try:
    from accelerate import init_empty_weights
    with init_empty_weights():
        skeleton = AutoModel.from_config(cfg, trust_remote_code=True)
    top = [n for n, _ in skeleton.named_children()]
    skip = [n for n in top if n != 'model']
    del skeleton
except Exception as e:
    print('Détection de la tête impossible (%s) : liste par défaut' % type(e).__name__)
    top, skip = [], ['score', 'lm_head', 'classifier', 'value_head']
print('Modules de premier niveau :', top, '| non compressés :', skip)
bnb8 = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
pmodel = AutoModel.from_pretrained(PRM, device_map={'': 1}, quantization_config=bnb8,
                                   torch_dtype=torch.float16, trust_remote_code=True).eval()
print('Critic chargé sur GPU 1 en %.0f s | classe : %s | VRAM %.1f Go' %
      (time.time() - t0, type(pmodel).__name__, torch.cuda.memory_allocated(1)/1e9))

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
SEP = '<extra_0>'
SEP_ID = ptok.encode(SEP)[0]
MAX_TOK = 3800

def prm_scores(question, steps):
    """Probabilité que chaque étape soit correcte (liste), ou None si la séquence est trop longue."""
    resp = SEP.join(steps) + SEP
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question},
                {'role': 'assistant', 'content': resp}]
    conv = ptok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    ids = ptok.encode(conv, return_tensors='pt')
    if ids.shape[1] > MAX_TOK:
        return None
    ids = ids.to(pmodel.device)
    with torch.no_grad():
        out = pmodel(input_ids=ids)
    logits = out[0] if isinstance(out, (tuple, list)) else getattr(out, 'logits', out[0])
    probs = torch.softmax(logits.float(), dim=-1)[0]
    mask = (ids[0] == SEP_ID)
    return probs[mask][:, 1].tolist()

good = prm_scores("What is 12 * 13?", ["We compute 12 * 13 = 12 * 10 + 12 * 3 = 120 + 36 = 156.", "The answer is $\\boxed{156}$."])
bad = prm_scores("What is 12 * 13?", ["We compute 12 * 13 = 12 * 10 + 12 * 3 = 120 + 26 = 146.", "The answer is $\\boxed{146}$."])
print('juste :', [round(x, 3) for x in good], '| faux :', [round(x, 3) for x in bad])
assert good is not None and bad is not None and len(good) == 2 and len(bad) == 2, "Séparateur non reconnu"
assert all(math.isfinite(x) for x in good + bad), "Scores non finis (NaN)"
assert min(good) > min(bad), "Le Critic ne distingue pas juste/faux : ne pas continuer, envoyer cette sortie"
print('Test de bon sens du Critic : OK')
