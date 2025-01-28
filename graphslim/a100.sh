#!/bin/bash --login
#SBATCH --time=8:00:00            # Wall clock tim
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --job-name=octdos_a100_job
#SBATCH --account=wang-compbio

# Load necessary modules or environment variables if needed
export PATH="/mnt/scratch/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

echo '==== Start Running Job ===='

# Retrieve arguments
DATASET=$1      # e.g., flickr, yelp, etc.
SPLIT_IDX=$2    # e.g., 1, 2, 3
ALPHA=$3        # Hyperparameter alpha
BETA=$4         # Hyperparameter beta
GAMMA=$5        # Hyperparameter gamma
LOG_DIR_BASE=$6 # Base name for log directory, e.g., large_jan17

# Define where logs go
LOG_DIR="/mnt/scratch/yangji73/gsb/janlogs/${LOG_DIR_BASE}/${DATASET}_si${SPLIT_IDX}"
mkdir -p "$LOG_DIR"

# Build a log filename
LOG_FILE="${LOG_DIR}/log_a${ALPHA}_b${BETA}_g${GAMMA}.log"

# Check if the job has been completed
if [ -f "$LOG_FILE" ]; then
  if grep -q "+" "$LOG_FILE"; then
    echo "Skipping: Completed alpha=$ALPHA beta=$BETA gamma=$GAMMA"
    exit 0
  else
    echo "Resuming: Incomplete alpha=$ALPHA beta=$BETA gamma=$GAMMA"
  fi
else
  echo "Starting: alpha=$ALPHA beta=$BETA gamma=$GAMMA"
fi

# Execute the training script
python train_split.py \
  -D "$DATASET" \
  --si "$SPLIT_IDX" \
  --agg_alpha "$ALPHA" \
  --agg_beta "$BETA" \
  --agg_gamma "$GAMMA" \
  > "$LOG_FILE" 2>&1

echo '==== Finished Running Job ===='

