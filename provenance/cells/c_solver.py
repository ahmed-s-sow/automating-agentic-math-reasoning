import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # limite la fragmentation de la mémoire GPU
os.environ['TOKENIZERS_PARALLELISM'] = 'false'   # supprime les avertissements « forked » (sans effet sur les résultats)
import time, re, json, math, os, sys, torch, transformers
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = 'deepseek-ai/deepseek-math-7b-instruct'
t0 = time.time()
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={'': 0}).eval()
CTX = model.config.max_position_embeddings
BOS = '<｜begin▁of▁sentence｜>'; EOS = '<｜end▁of▁sentence｜>'
raw = Tokenizer.from_file(hf_hub_download(MODEL, 'tokenizer.json'))
tok = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token=BOS, eos_token=EOS, pad_token=EOS, padding_side='left')
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
def build_user(msg):
    return BOS + 'User: ' + msg + '\n\nAssistant:'
_p = build_user("What is 2+3?" + SUFFIX)
_ids = tok(_p, add_special_tokens=False)['input_ids']
assert tok.decode(_ids) == _p, "Tokenizer incorrect : arrêter ici"
assert _ids.count(tok.bos_token_id) == 1
print('Solver chargé sur GPU 0 en %.0f s | contexte %d | VRAM %.1f Go | transformers %s' %
      (time.time() - t0, CTX, torch.cuda.memory_allocated(0)/1e9, transformers.__version__))
