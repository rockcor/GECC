#!/bin/bash

# Put your small datasets here
large_datasets=("ogbn-arxiv" "ogbn-products" "reddit")
si_values=("1" "1+2" "1+2+3" "1+2+3+4" "1+2+3+4+5") # Cumulative sums: 1, 1+2, 1+2+3, ...

for dataset in "${large_datasets[@]}"; do
  for si in "${si_values[@]}"; do
    echo "Submitting for dataset=${dataset}, si=${si}"
    sbatch a100_eval.sh "$dataset" "$si"
  done
done

echo "All small-dataset experiments have been submitted."
