#!/bin/bash
# submit_mix.sh: A submission driver that selects either k80.sh or a100.sh based on the dataset.

# Maximum number of jobs allowed per user
MAX_JOBS=64
SLEEP_TIME=60

# Dataset group definitions
small_datasets=("cora" "citeseer" "pubmed" "flickr")
large_datasets=("ogbn-arxiv" "reddit")
products_dataset="ogbn-products"

# Hyperparameter search space definitions
eval_wd_options=(0.0005 0.001)
lr_epochs_map=("0.01:300")
fuzziness_values_small=(1.0 1.1 1.3 1.4 1.45 1.5 1.6)
agg_values=(-0.1 0 0.1 0.3 0.5 0.6 0.7 0.8 0.9)
rep_fuzz_values=(5 20)

# Base directory for training logs (will be passed to the job script)
BASE_LOG_DIR="/mnt/scratch/sgong36/gsb/hyperparam_tuning"

# Function: Check current job count and wait if it exceeds MAX_JOBS.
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

# Loop over split indices (example uses only "1+2+3+4+5")
for si in "1+2+3+4+5"; do
  # Loop over all datasets (small, large, and products)
  for dataset in "${small_datasets[@]}" "${large_datasets[@]}" "$products_dataset"; do
    for eval_wd in "${eval_wd_options[@]}"; do
      for lr_epoch in "${lr_epochs_map[@]}"; do
        # Parse lr and eval_epochs from lr_epochs_map.
        lr=${lr_epoch%%:*}
        eval_epochs=${lr_epoch##*:}
        for alpha in "${agg_values[@]}"; do
          for beta in "${agg_values[@]}"; do
            for gamma in "${agg_values[@]}"; do
              # Only submit if sum of aggregation parameters > 0.8.
              sum=$(echo "$alpha + $beta + $gamma" | bc -l)
              if (( $(echo "$sum > 0.8" | bc -l) )); then
                # Choose hyperparameters and job script based on dataset type.
                if [[ " ${small_datasets[*]} " == *" ${dataset} "* ]]; then
                  # For small datasets, vary fuzziness and rep_fuzz.
                  fuzziness_array=("${fuzziness_values_small[@]}")
                  rep_fuzz_array=("${rep_fuzz_values[@]}")
                  job_script="k80_tune.sh"
                else
                  # For large datasets and products, fix fuzziness and rep_fuzz to 1.
                  fuzziness_array=(1.0)
                  rep_fuzz_array=(1)
                  job_script="a100_tune.sh"
                fi

                for fuzziness in "${fuzziness_array[@]}"; do
                  for rep_fuzz in "${rep_fuzz_array[@]}"; do
                    # Define the log file (for skip/resume logic)
                    LOG_DIR="${BASE_LOG_DIR}/${dataset}_si${si}"
                    mkdir -p "$LOG_DIR"
                    LOG_FILE="${LOG_DIR}/log_fuzz${fuzziness}_rep${rep_fuzz}_a${alpha}_b${beta}_g${gamma}_lr${lr}_ep${eval_epochs}.log"
                    
                    if [ -f "$LOG_FILE" ]; then
                      if grep -q "+/-" "$LOG_FILE"; then
                        echo "Skipping: Completed job for ${dataset} si=${si}, eval_wd=${eval_wd}, fuzziness=${fuzziness}, rep_fuzz=${rep_fuzz}"
                        continue
                      else
                        echo "Resuming incomplete job for ${dataset} si=${si}, eval_wd=${eval_wd}, fuzziness=${fuzziness}, rep_fuzz=${rep_fuzz}"
                      fi
                    else
                      echo "Starting new job for ${dataset} si=${si}, eval_wd=${eval_wd}, fuzziness=${fuzziness}, rep_fuzz=${rep_fuzz}"
                    fi

                    echo "Submitting using ${job_script}: dataset=${dataset}, si=${si}, eval_wd=${eval_wd}, lr=${lr}, epochs=${eval_epochs}, fuzziness=${fuzziness}, rep_fuzz=${rep_fuzz}, alpha=${alpha}, beta=${beta}, gamma=${gamma}"
                    
                    check_job_count
                    sbatch "$job_script" "$dataset" "$si" "$eval_wd" "$fuzziness" "$rep_fuzz" "$alpha" "$beta" "$gamma" "$lr" "$eval_epochs" "$BASE_LOG_DIR"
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

