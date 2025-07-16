#!/bin/bash

# -----------------------------------------------------------------------------
# 1) ACTIVATE YOUR CONDA ENV
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# 2) DEFINE HYPERPARAMETERS
# -----------------------------------------------------------------------------
DATASET="ogbn-products"        # Dataset name
METHOD="gecc"         # Method name
AGG_ALPHA=0.1        # Alpha hyperparameter
AGG_BETA=0.0         # Beta hyperparameter
AGG_GAMMA=0.9       # Gamma hyperparameter
EWD=0.001           # EWD hyperparameter
FUZZINESS=1        # Fuzziness hyperparameter
REP=1               # Replication count
DEPTH=2             # Default depth

# -----------------------------------------------------------------------------
# 3) DETERMINE WHETHER TO RUN EVOLVING OR NON-EVOLVING SETTING
# -----------------------------------------------------------------------------
# Default to non-evolving setting
sis=("1+2+3+4+5")
EVOLVE_FLAG=""

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --depth)
            DEPTH="$2"
            shift 2
            ;;
        --evolve)
            sis=("1" "1+2" "1+2+3" "1+2+3+4" "1+2+3+4+5")
            EVOLVE_FLAG="--evolve"
            # Update parameters for evolve mode
            AGG_ALPHA=0.3
            AGG_BETA=0.0
            AGG_GAMMA=0.6
            EWD=0.0005
            shift
            ;;
        *)
            shift
            ;;
    esac
done

# Validate depth parameter
if ! [[ "$DEPTH" =~ ^[0-5]$ ]]; then
    echo "Error: Depth must be between 0 and 5"
    exit 1
fi

# -----------------------------------------------------------------------------
# 4) RUN TRAINING LOCALLY FOR EACH SPLIT
# -----------------------------------------------------------------------------
for si in "${sis[@]}"; do

  echo "==== Starting job with dataset=${DATASET}, method=${METHOD}, si=${si} ===="
  echo "alpha=${AGG_ALPHA}, beta=${AGG_BETA}, gamma=${AGG_GAMMA}, ewd=${EWD}, fuzziness=${FUZZINESS}, rep=${REP}, depth=${DEPTH} ${EVOLVE_FLAG}"

  python train_split.py \
    --dataset   "${DATASET}" \
    --method    "${METHOD}"  \
    --si        "${si}"      \
    --agg_alpha "${AGG_ALPHA}" \
    --agg_beta  "${AGG_BETA}"  \
    --agg_gamma "${AGG_GAMMA}" \
    --ewd       "${EWD}" \
    --fuzziness "${FUZZINESS}" \
    --rep_fuzz  "${REP}" \
    --depth     "${DEPTH}" \
    $EVOLVE_FLAG  # Conditionally add --evolve only if evolving mode is enabled

  echo "==== Finished SI=${si} ===="

done

echo "All runs finished."

