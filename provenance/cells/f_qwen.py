QNAME = CONFIG['meta_agent']
def load_qwen():
    """Charge le Meta-Agent sur GPU 0 (idempotent). Il est libéré pendant la génération du Solver pour éviter le manque de mémoire."""
    global qtok, qmodel
    if 'qmodel' in globals(): return
    t0 = time.time()
    qtok = AutoTokenizer.from_pretrained(QNAME); qtok.padding_side = 'left'
    qmodel = AutoModelForCausalLM.from_pretrained(QNAME, quantization_config=bnb, device_map={'': 0}).eval()
    print('Meta-Agent chargé en %.0f s | VRAM GPU0 %.1f Go' % (time.time() - t0, torch.cuda.memory_allocated(0) / 1e9), flush=True)

def qwen_generate(user_msgs, system, max_new):
    texts = [qtok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': m}],
                                      tokenize=False, add_generation_prompt=True) for m in user_msgs]
    enc = qtok(texts, return_tensors='pt', padding=True, return_token_type_ids=False).to(qmodel.device)
    plen = enc['input_ids'].shape[1]
    with torch.no_grad():
        out = qmodel.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=qtok.pad_token_id)
    return [qtok.decode(o[plen:], skip_special_tokens=True) for o in out]

def free_meta():
    import gc
    for n in ('qmodel', 'qtok'):
        if n in globals(): del globals()[n]
    gc.collect(); torch.cuda.empty_cache()
    print('Meta-Agent libéré | VRAM GPU0 %.1f Go' % (torch.cuda.memory_allocated(0) / 1e9), flush=True)

load_qwen()
_t = qwen_generate(["Say OK."], "You are concise.", 8)[0]
assert len(_t.strip()) > 0, "Le Meta-Agent ne produit rien"
print('Test du Meta-Agent :', repr(_t))
free_meta()
