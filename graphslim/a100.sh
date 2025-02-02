#!/bin/bash --login
#SBATCH --time=8:00:00  # Wall clock time
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --job-name=hyperparam_tuning
#SBATCH --account=wang-compbio

# Initialize your Conda environment
export PATH="/mnt/home/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

echo '==== Start Running ===='

# Positional arguments from sbatch
DATASET=$1      # Dataset name
SPLIT_IDX=$2    # SI index
EWD=$3          # eval_wd
FUZZINESS=$4    # fuzziness
ALPHA=$5        # agg_alpha
BETA=$6         # agg_beta
GAMMA=$7        # agg_gamma
LR=$8           # learning rate
EPOCHS=$9       # eval_epochs

# Define where logs go
LOG_DIR="/mnt/scratch/yangji73/gsb/janlogs/hyperparam_tuning/${DATASET}_si${SPLIT_IDX}"
mkdir -p "$LOG_DIR"

# Log file for this hyperparameter setting
log_file="${LOG_DIR}/log_fuzz${FUZZINESS}_a${ALPHA}_b${BETA}_g${GAMMA}_lr${LR}_ep${EPOCHS}.log"

# Skip if we see a sign of successful completion
if [ -f "$log_file" ]; then
  if grep -q "+/-" "$log_file"; then
    echo "Skipping: Completed fuzziness=$FUZZINESS alpha=$ALPHA beta=$BETA gamma=$GAMMA lr=$LR epochs=$EPOCHS"
    exit 0
  else
    echo "Resuming: Incomplete fuzziness=$FUZZINESS alpha=$ALPHA beta=$BETA gamma=$GAMMA lr=$LR epochs=$EPOCHS"
  fi
else
  echo "Starting: fuzziness=$FUZZINESS alpha=$ALPHA beta=$BETA gamma=$GAMMA lr=$LR epochs=$EPOCHS"
fi

# Run the training script
python train_split.py \
  -M gecc \
  --fuzziness "$FUZZINESS" \
  --agg_alpha "$ALPHA" \
  --agg_beta "$BETA" \
  --agg_gamma "$GAMMA" \
  --si "$SPLIT_IDX" \
  -D "$DATASET" \
  --eval_wd "$EWD" \
  --lr "$LR" \
  --eval_epochs "$EPOCHS" \
  >"$log_file" 2>&1

echo '==== Finished Running ===='
