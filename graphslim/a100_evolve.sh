#!/bin/bash --login
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --job-name=univ
#SBATCH --account=wang-compbio

# -----------------------------------------------------------------------------
# 1) ACTIVATE YOUR CONDA ENV
# -----------------------------------------------------------------------------
export PATH="/mnt/scratch/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

# -----------------------------------------------------------------------------
# 2) GRAB ARGUMENTS
# -----------------------------------------------------------------------------
DATASET="$1"     # e.g., "CiteSeer"
METHOD="$2"      # e.g., "eca"

AGG_ALPHA="$3"   # e.g., "0.3"
AGG_BETA="$4"    # e.g., "0.0"
AGG_GAMMA="$5"   # e.g., "0.6"

mkdir -p logs/evolve_2

# Example: array of splits
sis=("1" "1+2" "1+2+3" "1+2+3+4" "1+2+3+4+5")

for si in "${sis[@]}"; do
  LOGFILE="logs/evolve_2/${DATASET}_${METHOD}_${si}.log"
  echo "==== Starting job with dataset=${DATASET}, method=${METHOD}, si=${si} ===="
  echo "alpha=${AGG_ALPHA}, beta=${AGG_BETA}, gamma=${AGG_GAMMA}"

  # -----------------------------------------------------------------------------
  # 3) RUN YOUR PYTHON SCRIPT, PASSING IN ALL PARAMS
  # -----------------------------------------------------------------------------
  python train_split.py \
    --dataset   "${DATASET}" \
    --method    "${METHOD}"  \
    --si        "${si}"      \
    --agg_alpha "${AGG_ALPHA}" \
    --agg_beta  "${AGG_BETA}"  \
    --agg_gamma "${AGG_GAMMA}" \
    --evolve \
    > "${LOGFILE}" 2>&1

  echo "Log is saved to ${LOGFILE}"
  echo "==== Finished SI=${si} ===="
done

echo "All evolve runs finished."

