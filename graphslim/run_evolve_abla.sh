#!/bin/bash

##############################################################################
# 1) DEFINE YOUR DATASETS (all lowercase) AND METHODS
##############################################################################
datasets=("cora" "citeseer")
#datasets=("cora" "citeseer" "pubmed" "ogbn-arxiv" "ogbn-products" "flickr" "reddit”)
methods=("eca")

##############################################################################
# 2) DEFINE ALPHA/BETA/GAMMA AS BASH ASSOCIATIVE ARRAYS
##############################################################################
declare -A agg_alpha
declare -A agg_beta
declare -A agg_gamma

# citeseer
agg_alpha["citeseer"]=0.3
agg_beta["citeseer"]=0.9
agg_gamma["citeseer"]=0.0

# cora
agg_alpha["cora"]=0.3
agg_beta["cora"]=0.9
agg_gamma["cora"]=0

# pubmed
agg_alpha["pubmed"]=0.3
agg_beta["pubmed"]=0.9
agg_gamma["pubmed"]=0.0

# ogbn-arxiv
agg_alpha["ogbn-arxiv"]=0.5
agg_beta["ogbn-arxiv"]=0.5
agg_gamma["ogbn-arxiv"]=0.3

# ogbn-products
agg_alpha["ogbn-products"]=0.0
agg_beta["ogbn-products"]=0.0
agg_gamma["ogbn-products"]=0.9

# flickr
agg_alpha["flickr"]=0.5
agg_beta["flickr"]=0.5
agg_gamma["flickr"]=0.5

# reddit
agg_alpha["reddit"]=0.5
agg_beta["reddit"]=0.9
agg_gamma["reddit"]=0.5

##############################################################################
# 3) OTHER (SHARED) HYPERPARAMETERS
##############################################################################

##############################################################################
# 4) LOOP OVER DATASETS & METHODS, SUBMIT JOBS
##############################################################################
for dataset in "${datasets[@]}"; do
  for method in "${methods[@]}"; do

    alpha_val=${agg_alpha[$dataset]}
    beta_val=${agg_beta[$dataset]}
    gamma_val=${agg_gamma[$dataset]}

    echo "Submitting job for dataset=$dataset with alpha=$alpha_val, beta=$beta_val, gamma=$gamma_val"

    sbatch a100_evolve.sh \
           "$dataset" \
           "$method" \
           "$alpha_val" \
           "$beta_val" \
           "$gamma_val"
  done
done

echo "All experiments have been submitted."

