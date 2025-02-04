#!/bin/bash --login
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:k80:1
#SBATCH --output=./slurmlog/%x_%j.out
# (No account is specified for k80 jobs)

# Initialize Conda environment
export PATH="/mnt/home/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

# Retrieve parameters:
# $1: DATASET
# $2: SI
# $3: EVAL_WD
# $4: FUZZINESS
# $5: REP_FUZZ
# $6: ALPHA
# $7: BETA
# $8: GAMMA
# $9: LR
# ${10}: EPOCHS
# ${11}: LOG_BASE_DIR

DATASET="$1"
SI="$2"
EVAL_WD="$3"
FUZZINESS="$4"
REP_FUZZ="$5"
ALPHA="$6"
BETA="$7"
GAMMA="$8"
LR="$9"
EPOCHS="${10}"
LOG_BASE_DIR="${11:-./slurmlog}"

# Set up log directory and file
LOG_DIR="${LOG_BASE_DIR}/${DATASET}_si${SI}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/log_fuzz${FUZZINESS}_rep${REP_FUZZ}_a${ALPHA}_b${BETA}_g${GAMMA}_lr${LR}_ep${EPOCHS}.log"

echo "Running job on k80 for dataset=${DATASET}, si=${SI}" | tee "$LOG_FILE"

python train_split.py \
  -M gecc \
  --fuzziness "$FUZZINESS" \
  --rep_fuzz "$REP_FUZZ" \
  --agg_alpha "$ALPHA" \
  --agg_beta "$BETA" \
  --agg_gamma "$GAMMA" \
  --si "$SI" \
  -D "$DATASET" \
  --eval_wd "$EVAL_WD" \
  --lr "$LR" \
  --eval_epochs "$EPOCHS" \
  >> "$LOG_FILE" 2>&1

echo "Finished job on k80" >> "$LOG_FILE"

