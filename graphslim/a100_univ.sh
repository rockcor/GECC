#!/bin/bash --login
#SBATCH --time=8:00:00          # Wall clock limit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --job-name=univ
#SBATCH --account=wang-compbio
# Activate your environment
export PATH="/mnt/home/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

# Grab arguments from run_comp.sh
DATASET=$1
METHOD=$2
SI=$3
mkdir -p logs/large

LOGFILE="logs/large_jan31/${DATASET}_${METHOD}_${SI}.log"

echo "==== Starting job with dataset=${DATASET}, method=${METHOD}, si=${SI} ===="
# Redirect both stdout and stderr to a single file
python train_split.py \
    --dataset "${DATASET}" \
    --method "${METHOD}" \
    --si "${SI}" \
    > "${LOGFILE}" 2>&1

echo "Log is saved to ${LOGFILE}"
echo "==== Job finished ===="
