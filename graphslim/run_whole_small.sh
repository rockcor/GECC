#!/bin/bash

# Put your large datasets here
small_datasets=("cora" "citeseer" "pubmed" "flickr")
sis=("1" "1+2" "1+2+3" "1+2+3+4" "1+2+3+4+5")

# Loop over each dataset and (optionally) each split index
for dataset in "${small_datasets[@]}"; do
  for si in "${sis[@]}"; do
    for me in "${methods[@]}"; do
      sbatch k80_eval.sh "$dataset" "$si"
    done
  done
done

echo "All large-dataset experiments have been submitted."
