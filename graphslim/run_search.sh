#!/bin/bash

# Put your small datasets here
declare -A eval_wd_map

# For example:
eval_wd_map["cora"]="0"
eval_wd_map["citeseer"]="0.001"
eval_wd_map["pubmed"]="0"
eval_wd_map["flickr"]="0.0"
eval_wd_map["ogbn-arxiv"]="0.0"
eval_wd_map["ogbn-products"]="0.0"
eval_wd_map["reddit"]="0.0"
small_datasets=("cora" "citeseer" "pubmed" "flickr")
large_datasets=("ogbn-arxiv" "ogbn-products" "reddit")

for dataset in "${small_datasets[@]}"; do
        for wd in ${eval_wd_map[$dataset]}; do
            echo "Submitting for dataset=${dataset}, si="1+2+3+4+5", eval_wd=${wd}"
            sbatch a100.sh "$dataset" "1+2+3+4+5" "$wd"
        done
    done
echo "All small-dataset experiments have been submitted."
for dataset in "${large_datasets[@]}"; do
        for wd in ${eval_wd_map[$dataset]}; do
            echo "Submitting for dataset=${dataset}, si="1+2+3+4+5", eval_wd=${wd}"
            sbatch a100.sh "$dataset" "1+2+3+4+5" "$wd"
        done
    done
echo "All Allarge-dataset experiments have been submitted."
