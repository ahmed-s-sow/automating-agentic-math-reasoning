import shutil, subprocess
if shutil.which('nvidia-smi') is None:
    raise RuntimeError("Pas de GPU. Kaggle : Session options > Accelerator > GPU T4 x2, puis relancer.")
print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout)
import torch
assert torch.cuda.is_available(), "GPU non visible par PyTorch : vérifier l'accélérateur, puis redémarrer la session"
NGPU = torch.cuda.device_count()
assert NGPU >= 2, "Il faut DEUX GPU (T4 x2) : un pour le Solver, un pour le Critic. Session options > Accelerator > GPU T4 x2."
for i in range(2):
    v = torch.cuda.get_device_properties(i).total_memory / 1e9
    print('GPU %d : %s | %.1f Go' % (i, torch.cuda.get_device_name(i), v))
    assert v > 14, "GPU %d trop petit (T4 15 Go attendu)" % i
GPU = torch.cuda.get_device_name(0)
import urllib.request
try:
    urllib.request.urlopen('https://huggingface.co', timeout=10); print('Internet : OK')
except Exception:
    raise RuntimeError("Pas d'accès Internet. Kaggle : Session options > Internet > On.")
