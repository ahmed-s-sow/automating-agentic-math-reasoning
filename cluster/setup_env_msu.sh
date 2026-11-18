# Environment used on the MSU ICER HPCC for all the runs of the thesis.
# Usage on the cluster:  source /mnt/scratch/$USER/meta_project/setup_env.sh
# (slurm/run_meta.sbatch sources this file from that location).
# $PROJ must contain the conda environment (env/) and the Hugging Face cache (hf_cache/).

module purge
module load Miniforge3
export PROJ=/mnt/scratch/$USER/meta_project
export HF_HOME=$PROJ/hf_cache
export PIP_CACHE_DIR=$PROJ/pip_cache
export CONDA_PKGS_DIRS=$PROJ/conda_pkgs
export TOKENIZERS_PARALLELISM=false
eval "$(conda shell.bash hook)"
conda activate $PROJ/env
unset PYTHONPATH                  # ignore les bibliothèques Python du cluster
export PYTHONNOUSERSITE=1         # ignore aussi ~/.local
