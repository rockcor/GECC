#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --account=a100v100
#SBATCH --output=./slurm_log/%x_%j.out   # SLURM output log: %x = job name, %j = job id


# Initialize and activate Conda environment
conda init bash >/dev/null 2>&1
source ~/.bashrc
conda activate pygdgl

echo "==== Start Running ===="

# Retrieve positional arguments:
#   $1: DATASET
#   $2: SI (split indices, e.g. "1" or "1+2+3+4+5")
#   $3: EVAL_WD (evaluation weight decay)
#   $4: FUZZINESS
#   $5: REP_FUZZ (replication factor for fuzzy clustering)
#   $6: ALPHA (agg_alpha)
#   $7: BETA (agg_beta)
#   $8: GAMMA (agg_gamma)
#   $9: LR (learning rate)
#   ${10}: EPOCHS (evaluation epochs)
DATASET=$1
SI=$2
EVAL_WD=$3
FUZZINESS=$4
REP_FUZZ=$5
ALPHA=$6
BETA=$7
GAMMA=$8
LR=$9
EPOCHS=${10}

# Define log directory and file; adjust the path as needed.
LOG_DIR="/scratch/sgong36/hyperparam_tuning/${DATASET}_si${SI}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/log_fuzz${FUZZINESS}_rep${REP_FUZZ}_a${ALPHA}_b${BETA}_g${GAMMA}_ewd${EVAL_WD}_lr${LR}_ep${EPOCHS}.log"


# Run the training script and redirect all output to the log file.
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
  > "$LOG_FILE" 2>&1

echo "==== Finished Running ===="

