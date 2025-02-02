#!/bin/bash

# Maximum number of jobs allowed in queue
MAX_JOBS=64  # Adjust this based on your cluster's limits
SLEEP_TIME=60  # Wait time (in seconds) before checking again

# Put your datasets here
small_datasets=("cora" "citeseer" "pubmed" "flickr")
large_datasets=("ogbn-arxiv" "ogbn-products" "reddit")

# Evaluation weight decay options
eval_wd_options=(0.0005 0.001)

# Learning rate and corresponding epochs
lr_epochs_map=("0.01:300" "0.001:600")

# Define fuzziness values
fuzziness_values=(1.0 1.5)

# Define the search space for agg_alpha, agg_beta, and agg_gamma
agg_values=(-0.3 -0.1 0.1 0.3 0.5 0.7 0.9)

# Function to check job count
check_job_count() {
  while true; do
    job_count=$(squeue -u $USER | wc -l)
    if (( job_count < MAX_JOBS )); then
      break
    else
      echo "Job queue full (${job_count}/${MAX_JOBS}). Sleeping for $SLEEP_TIME seconds..."
      sleep $SLEEP_TIME
    fi
  done
}

# Loop over datasets
for dataset in "${small_datasets[@]}" "${large_datasets[@]}"; do
  for eval_wd in "${eval_wd_options[@]}"; do
    for lr_epoch in "${lr_epochs_map[@]}"; do
      lr=${lr_epoch%%:*}      # Extract LR
      eval_epochs=${lr_epoch##*:}  # Extract Epochs
      for fuzziness in "${fuzziness_values[@]}"; do
        for alpha in "${agg_values[@]}"; do
          for beta in "${agg_values[@]}"; do
            for gamma in "${agg_values[@]}"; do
              sum=$(echo "$alpha + $beta + $gamma" | bc)
              if (( $(echo "$sum > 0" | bc -l) )); then
                check_job_count  # Ensure we don't exceed the job limit

                echo "Submitting: dataset=${dataset}, fuzziness=${fuzziness}, alpha=${alpha}, beta=${beta}, gamma=${gamma}, eval_wd=${eval_wd}, lr=${lr}, epochs=${eval_epochs}"
                sbatch a100.sh "$dataset" "1+2+3+4+5" "$eval_wd" "$fuzziness" "$alpha" "$beta" "$gamma" "$lr" "$eval_epochs"
              fi
            done
          done
        done
      done
    done
  done
done

