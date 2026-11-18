"""Télécharge les trois modèles dans $HF_HOME (à lancer une seule fois, sur un nœud avec Internet)."""
from huggingface_hub import snapshot_download
for m in ['deepseek-ai/deepseek-math-7b-instruct', 'Qwen/Qwen2.5-Math-PRM-7B', 'Qwen/Qwen2.5-7B-Instruct']:
    print('OK', m, '->', snapshot_download(m, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.py', '*.tiktoken']))
