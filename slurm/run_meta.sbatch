#!/bin/bash
# Lancement par lots (tableau Slurm) : chaque tâche traite une part des problèmes.
#   sbatch --array=0-3 slurm/run_meta.sbatch data/sample700 runs/sample700
#   (4 parts en parallèle ; mettre NPARTS égal au nombre de tâches du tableau)
#SBATCH --job-name=meta
#SBATCH --gpus=h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:59:00
#SBATCH --output=logs/meta_%A_%a.out
# Pour un A100 80 Go du Data Machine, remplacer la ligne --gpus par :
##SBATCH --gpus=a100:1
##SBATCH --account=data-machine
set -euo pipefail
DATA=${1:?dossier des données}; OUT=${2:?dossier de sortie}; NPARTS=${NPARTS:-${SLURM_ARRAY_TASK_COUNT:-1}}
cd "$SLURM_SUBMIT_DIR"
source /mnt/scratch/$USER/meta_project/setup_env.sh
unset PYTHONPATH; export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
which python; python -c "import regex, transformers; print(regex.__file__, transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/run_meta.py --data "$DATA" --out "$OUT" --shard ${SLURM_ARRAY_TASK_ID:-0}/$NPARTS ${EXTRA:-}
