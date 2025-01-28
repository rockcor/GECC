#!/bin/bash --login
#SBATCH --time=12:00:00            # Wall clock time
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:k80:1
#SBATCH --mem=20G
#SBATCH --job-name=octdos_k80_no_learning

# Initialize your Conda environment
export PATH="/mnt/scratch/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

echo '==== Start Running ===='

# Positional arguments from sbatch
DATASET=$1   # e.g. flickr, yelp, etc.
SPLIT_IDX=$2 # e.g. 1, 2, 3
EWD=$3 # e.g. 1, 2, 3

# Define where logs go
LOG_DIR="/mnt/scratch/yangji73/gsb/janlogs/small_jan16/${DATASET}_si${SPLIT_IDX}"
mkdir -p "$LOG_DIR"

# Hyperparameter definitions
STEP=0.1                   # Step size for alpha,beta in [0..1]

# Loop over alpha, beta, gamma
for alpha in $(seq 0 $STEP 1); do
  alpha=$(printf "%.1f" "$alpha")
  for beta in $(seq 0 $STEP 1); do
    beta=$(printf "%.1f" "$beta")
    for gamma in $(seq 0 $STEP 1); do
      gamma=$(printf "%.1f" "$gamma")
        log_file="${LOG_DIR}/log_a${alpha}_b${beta}_g${gamma}.log"
        # Skip if we see a sign of successful completion
        if [ -f "$log_file" ]; then
          if grep -q "+/-" "$log_file"; then
            echo "Skipping: Completed alpha=$alpha beta=$beta gamma=$gamma"
            continue
          else
            echo "Resuming: Incomplete alpha=$alpha beta=$beta gamma=$gamma"
          fi
        else
          echo "Starting: alpha=$alpha beta=$beta gamma=$gamma"
        fi

        # Run the training script
        python train_split.py \
          -D "$DATASET" \
          --si "$SPLIT_IDX" \
          --agg_alpha "$alpha" \
          --agg_beta "$beta" \
          --agg_gamma "$gamma" \
          --eval_wd "$EWD" \
          >"$log_file" 2>&1
      done
    done
  done

echo '==== Finished Running ===='
