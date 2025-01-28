#!/bin/bash

# Put your small datasets here
declare -A eval_wd_map

# For example:
eval_wd_map["cora"]="0.0005"
eval_wd_map["citeseer"]="0.001"
eval_wd_map["pubmed"]="0.0005"
eval_wd_map["flickr"]="0.01"
small_datasets=("cora" "citeseer" "pubmed" "flickr")

for dataset in "${small_datasets[@]}"; do
    for si in 1; do
        for wd in ${eval_wd_map[$dataset]}; do
            echo "Submitting for dataset=${dataset}, si=${si}, eval_wd=${wd}"
            sbatch k80.sh "$dataset" "$si" "$wd"
        done
    done
done
echo "All small-dataset experiments have been submitted."
