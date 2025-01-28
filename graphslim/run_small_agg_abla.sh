#!/bin/bash

# Put your large datasets here
small_datasets=("flickr")
methods=("eca")
sis=("1+2+3+4+5")

# Loop over each dataset and (optionally) each split index
for dataset in "${small_datasets[@]}"; do
  for si in "${sis[@]}"; do
    for me in "${methods[@]}"; do
      sbatch a100_agg_abla.sh "$dataset" "$me" "$si"
    done
  done
done

echo "All small-dataset experiments have been submitted."
