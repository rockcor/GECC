#!/bin/bash

# Put your large datasets here
small_datasets=("cora" "citeseer" "pubmed" "flickr")
methods=("geom")
sis=("1" "1+2" "1+2+3" "1+2+3+4" "1+2+3+4+5")

# Loop over each dataset and (optionally) each split index
for dataset in "${small_datasets[@]}"; do
  for si in "${sis[@]}"; do
    for me in "${methods[@]}"; do
      sbatch k80_univ.sh "$dataset" "$me" "$si"
    done
  done
done

echo "All small-dataset experiments have been submitted."
