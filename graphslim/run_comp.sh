#!/bin/bash

# Fixed dataset
DATASET="ogbn-arxiv"

# Methods you want to run
methods=("gcondx")

# Split indices (si) you want to try
sis=("1" "1+2" "1+2+3" "1+2+3+4" "1+2+3+4+5")

# Loop over methods and si, then submit
for method in "${methods[@]}"; do
  for si in "${sis[@]}"; do
    echo "Submitting job with dataset=${DATASET}, method=${method}, si=${si}"
    sbatch a100_univ.sh "${DATASET}" "${method}" "${si}"
  done
done

echo "All jobs submitted."
