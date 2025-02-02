#!/bin/bash

# Positional arguments
DATASET=$1      # e.g., flickr, yelp, etc.
SPLIT_IDX="1+2+3+4+5"   # e.g., 1, 2, 3
LOG_DIR_BASE=$2 # Base name for log directory, e.g., large_jan17

# Check if all arguments are provided
if [ $# -ne 3 ]; then
  echo "Usage: $0 <DATASET> <SPLIT_IDX> <LOG_DIR_BASE>"
  exit 1
fi

# Hyperparameter definitions
STEP=0.3        # Step size for alpha, beta, gamma

# Define ranges for hyperparameters
ALPHA_START=0.0
ALPHA_END=1.0
BETA_START=0.0
BETA_END=1.0
GAMMA_START=0.0
GAMMA_END=1.0

# Function to generate a sequence with decimal steps
seq_float() {
  awk -v start="$1" -v step="$2" -v end="$3" 'BEGIN{
    for(i=start; i<=end+1e-8; i+=step) printf "%.1f\n", i
  }'
}

# Iterate over hyperparameter combinations
for ALPHA in $(seq_float $ALPHA_START $STEP $ALPHA_END); do
  for BETA in $(seq_float $BETA_START $STEP $BETA_END); do
    for GAMMA in $(seq_float $GAMMA_START $STEP $GAMMA_END); do
      
      # Optional: Add any condition to skip certain combinations
      # Example: Skip if alpha + beta + gamma > 1.0
      # if (( $(echo "$ALPHA + $BETA + $GAMMA > 1.0" | bc -l) )); then
      #   continue
      # fi

      # Submit the job with the current hyperparameters
      sbatch a100.sh "$DATASET" "$SPLIT_IDX" "$ALPHA" "$BETA" "$GAMMA" "$LOG_DIR_BASE"

      # Optional: Add a short delay to prevent overwhelming the scheduler
      # sleep 0.1
    done
  done
done

echo "All jobs submitted."

