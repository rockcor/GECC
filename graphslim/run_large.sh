#!/bin/bash

# Put your large datasets here
#small_datasets=("ogbn-arxiv" "ogbn-products" "reddit")
small_datasets=("flickr")
methods=("random" "herding" "kcenter" "gcond" "gcdm" "simgc" "doscondx")
sis=("1" "1+2" "1+2+3" "1+2+3+4" "1+2+3+4+5")
#sis=("1+2+3+4")

# Loop over each dataset and (optionally) each split index
for dataset in "${small_datasets[@]}"; do
  for si in "${sis[@]}"; do
    for me in "${methods[@]}"; do
      sbatch a100_univ.sh "$dataset" "$me" "$si"
    done
  done
done

echo "All large-dataset experiments have been submitted."
