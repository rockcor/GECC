#!/bin/bash
# Refined job submission script for hyperparameter tuning

# Maximum number of jobs allowed per user (adjust based on cluster policy)
MAX_JOBS=256
# Sleep interval (in seconds) to wait when job queue is full
SLEEP_TIME=60

# Define available partitions (all in one array)
A10G_PARTITIONS=("a10g-1-gm24-c32-m128" "a10g-4-gm96-c48-m192" "a10g-8-gm192-c192-m768" "a100-8-gm320-c96-m1152" "a100-8-gm640-c96-m1152")

# Dataset definitions
small_datasets=("cora" "citeseer" "pubmed")
large_datasets=("ogbn-arxiv" "reddit" "flickr")
products_dataset="ogbn-products"

# Hyperparameter search space definitions
eval_wd_options=(0.0005 0.001)
lr_epochs_map=("0.01:300")
# For small datasets, test a range of fuzziness values.
fuzziness_values_small=(1.0 1.1 1.3 1.4 1.45 1.5 1.6)
# Aggregation hyperparameters search space
agg_values=(-0.1 0 0.1 0.3 0.5 0.6 0.7 0.8 0.9)
# rep_fuzz values (only used for small datasets)
rep_fuzz_values=(5 20)

# Base directory for training logs (should match what a100.sh uses)
BASE_LOG_DIR="/scratch/sgong36/hyperparam_tuning"

# Function: Check current job count (excluding header) and wait if the limit is reached.
check_job_count() {
  while true; do
    job_count=$(squeue -u "$USER" | tail -n +2 | wc -l)
    if (( job_count < MAX_JOBS )); then
      break
    else
      echo "Job queue full (${job_count}/${MAX_JOBS}). Sleeping for ${SLEEP_TIME} seconds..."
      sleep "${SLEEP_TIME}"
    fi
  done
}

# Loop over the two split indices (si values)
for si in "1" "1+2+3+4+5"; do
  # Loop over all datasets (small, large, and products)
  for dataset in "${small_datasets[@]}" "${large_datasets[@]}" "$products_dataset"; do
    for eval_wd in "${eval_wd_options[@]}"; do
      for lr_epoch in "${lr_epochs_map[@]}"; do
        # Parse learning rate and evaluation epochs from the lr_epochs_map string
        lr=${lr_epoch%%:*}
        eval_epochs=${lr_epoch##*:}
        for alpha in "${agg_values[@]}"; do
          for beta in "${agg_values[@]}"; do
            for gamma in "${agg_values[@]}"; do
              # Compute the sum of aggregation parameters; require sum > 0.5
              sum=$(echo "$alpha + $beta + $gamma" | bc -l)
              if (( $(echo "$sum > 0.8" | bc -l) )); then
                # Set hyperparameters based on dataset type:
                #   - For small datasets: vary fuzziness and rep_fuzz.
                #   - For large datasets and products: fix fuzziness to 1 and rep_fuzz to 1.
                if false; then
                  # Dummy condition; not used since we're tuning all datasets with the list.
                  :
                fi
                if [[ " ${small_datasets[*]} " == *" ${dataset} "* ]]; then
                  fuzziness_array=("${fuzziness_values_small[@]}")
                  rep_fuzz_array=("${rep_fuzz_values[@]}")
                else
                  fuzziness_array=(1.0)
                  rep_fuzz_array=(1)
                fi

                # Loop over the selected fuzziness values and rep_fuzz factors.
                for fuzziness in "${fuzziness_array[@]}"; do
                  for rep_fuzz in "${rep_fuzz_array[@]}"; do
                    # Randomly choose a partition from the list.
                    partition=${A10G_PARTITIONS[$((RANDOM % ${#A10G_PARTITIONS[@]}))]}

                    # Define the log directory and log file (should match a100.sh settings)
                    LOG_DIR="${BASE_LOG_DIR}/${dataset}_si${si}"
                    mkdir -p "$LOG_DIR"
                    LOG_FILE="${LOG_DIR}/log_fuzz${fuzziness}_rep${rep_fuzz}_a${alpha}_b${beta}_g${gamma}_lr${lr}_ep${eval_epochs}.log"

                    # Skip logic: If the log file exists and contains the completion marker "+/-", skip submission.
                    if [ -f "$LOG_FILE" ]; then
                      if grep -q "+/-" "$LOG_FILE"; then
                        echo "Skipping: Completed job for dataset=${dataset}, si=${si}, eval_wd=${eval_wd}, fuzziness=${fuzziness}, rep_fuzz=${rep_fuzz}"
                        continue
                      else
                        echo "Resuming incomplete job for dataset=${dataset}, si=${si}, eval_wd=${eval_wd}, fuzziness=${fuzziness}, rep_fuzz=${rep_fuzz}"
                      fi
                    else
                      echo "Starting new job for dataset=${dataset}, si=${si}, eval_wd=${eval_wd}, fuzziness=${fuzziness}, rep_fuzz=${rep_fuzz}"
                    fi

                    echo "Submitting: dataset=${dataset}, si=${si}, partition=${partition}, eval_wd=${eval_wd}, lr=${lr}, epochs=${eval_epochs}, fuzziness=${fuzziness}, rep_fuzz=${rep_fuzz}, alpha=${alpha}, beta=${beta}, gamma=${gamma}"
                    
                    check_job_count  # Wait if job queue is full
                    
                    sbatch --partition="$partition" a100.sh \
                      "$dataset" "$si" "$eval_wd" "$fuzziness" "$rep_fuzz" \
                      "$alpha" "$beta" "$gamma" "$lr" "$eval_epochs"
                  done
                done
              fi
            done
          done
        done
      done
    done
  done
done

