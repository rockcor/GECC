#!/bin/bash

# Put your large datasets here
large_datasets=("ogbn-arxiv" "reddit" "ogbn-products")
methods=("eca")
sis=("1" "1+2" "1+2+3" "1+2+3+4" "1+2+3+4+5")

# Loop over each dataset and (optionally) each split index
for dataset in "${large_datasets[@]}"; do
  for si in "${sis[@]}"; do
    for me in "${methods[@]}"; do
      sbatch a100_agg_abla.sh "$dataset" "$me" "$si"
    done
  done
done

echo "All large-dataset experiments have been submitted."
