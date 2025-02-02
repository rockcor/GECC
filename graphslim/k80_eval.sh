#!/bin/bash --login
#SBATCH --time=2:00:00          # Wall clock limit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:k80:1
#SBATCH --mem=20G
#SBATCH --job-name=univ
# Activate your environment
export PATH="/mnt/scratch/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

# Grab arguments from run_comp.sh
DATASET=$1
SI=$2
# Make sure logs/comp/ exists
mkdir -p logs/whole

LOGFILE="logs/whole/${DATASET}_${SI}.log"

echo "==== Starting job with dataset=${DATASET}, method=${METHOD}, si=${SI} ===="
# Redirect both stdout and stderr to a single file
python run_eval.py \
  --dataset "${DATASET}" \
  --si "${SI}" \
  -W \
>"${LOGFILE}" 2>&1

echo "Log is saved to ${LOGFILE}"
echo "==== Job finished ===="
