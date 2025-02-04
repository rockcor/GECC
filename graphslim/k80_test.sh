#!/bin/bash
# k80_a100.sh
# This script chooses the GPU configuration based on the dataset.
# For small datasets (cora, citeseer, pubmed) it uses:
#   GPU: k80, Time: 12:00:00, Memory: 20G, and does NOT specify an account.
# For all other datasets it uses:
#   GPU: a100, Time: 8:00:00, Memory: 80G, and sets account=wang-compbio.
#
# Test Mode: If the environment variable TEST_RUN is set (non-empty), the script runs
# directly (without re-exec/sbatch) and outputs all logs to the screen.

if [ -n "$TEST_RUN" ]; then
    echo "Running in TEST mode (output to screen) ..."
    DATASET="$1"
    case "$DATASET" in
        cora|citeseer|pubmed|ogbn-arxiv)
            GPU_TYPE="k80"
            SLURM_TIME="12:00:00"
            SLURM_MEM="20G"
            ACCOUNT=""      # No account for k80 jobs
            ;;
        *)
            GPU_TYPE="a100"
            SLURM_TIME="8:00:00"
            SLURM_MEM="80G"
            ACCOUNT="wang-compbio"
            ;;
    esac

    echo "==== Start Running on GPU: ${GPU_TYPE} (Test Mode) ===="
    echo "Dataset: $1"
    echo "Time: ${SLURM_TIME}, Memory: ${SLURM_MEM}"
    if [ -n "$ACCOUNT" ]; then
        echo "Account: ${ACCOUNT}"
    else
        echo "No account specified (using k80 configuration)"
    fi

    # Retrieve parameters passed to the script (beyond the dataset)
    DATASET="$1"
    SI="$2"
    EVAL_WD="$3"
    FUZZINESS="$4"
    REP_FUZZ="$5"
    ALPHA="$6"
    BETA="$7"
    GAMMA="$8"
    LR="$9"
    EPOCHS="${10}"

    echo "Running job for dataset=${DATASET}, si=${SI}, eval_wd=${EVAL_WD}, fuzziness=${FUZZINESS}, rep_fuzz=${REP_FUZZ}"
    echo "Parameters: agg_alpha=${ALPHA}, agg_beta=${BETA}, agg_gamma=${GAMMA}, lr=${LR}, epochs=${EPOCHS}"
    
    # Run the training script; output appears on the screen.
    python train_split.py \
      -M gecc \
      --fuzziness "$FUZZINESS" \
      --rep_fuzz "$REP_FUZZ" \
      --agg_alpha "$ALPHA" \
      --agg_beta "$BETA" \
      --agg_gamma "$GAMMA" \
      --si "$SI" \
      -D "$DATASET" \
      --eval_wd "$EVAL_WD" \
      --lr "$LR" \
      --eval_epochs "$EPOCHS"
    
    echo "==== Finished Running ===="
    exit 0
fi

# If not in test mode, then perform the re-exec via sbatch.
if [ -z "$__REEXEC" ]; then
    export __REEXEC=1
    DATASET="$1"
    case "$DATASET" in
        cora|citeseer|pubmed)
            export GPU_TYPE="k80"
            export SLURM_TIME="12:00:00"
            export SLURM_MEM="20G"
            export ACCOUNT=""
            ;;
        *)
            export GPU_TYPE="a100"
            export SLURM_TIME="8:00:00"
            export SLURM_MEM="80G"
            export ACCOUNT="wang-compbio"
            ;;
    esac
    # Re-execute this script under sbatch with all environment variables exported.
    exec sbatch --export=ALL "$0" "$@"
fi

#SBATCH --time=${SLURM_TIME}            # Wall clock time as determined above
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=${SLURM_MEM}              # Memory based on GPU type
#SBATCH --gres=gpu:${GPU_TYPE}:1         # GPU type based on dataset
#SBATCH --output=./slurm_log/%x_%j.out    # SLURM output log in ./slurm_log directory
#SBATCH --account=${ACCOUNT}             # Only set for a100 jobs; for k80, this remains empty

# Initialize Conda environment
export PATH="/mnt/home/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

echo "==== Start Running on GPU: ${GPU_TYPE} ===="
echo "Dataset: $1"
echo "Time: ${SLURM_TIME}, Memory: ${SLURM_MEM}"
if [ -n "$ACCOUNT" ]; then
    echo "Account: ${ACCOUNT}"
else
    echo "No account specified (using k80 configuration)"
fi

# Retrieve parameters passed to the script (beyond the dataset)
DATASET="$1"
SI="$2"
EVAL_WD="$3"
FUZZINESS="$4"
REP_FUZZ="$5"
ALPHA="$6"
BETA="$7"
GAMMA="$8"
LR="$9"
EPOCHS="${10}"

# Define a log directory and log file (adjust path as needed)
LOG_DIR="./logs/${DATASET}_si${SI}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/log_fuzz${FUZZINESS}_rep${REP_FUZZ}_a${ALPHA}_b${BETA}_g${GAMMA}_lr${LR}_ep${EPOCHS}.log"

echo "Running job for dataset=${DATASET}, si=${SI}, eval_wd=${EVAL_WD}, fuzziness=${FUZZINESS}, rep_fuzz=${REP_FUZZ}" | tee "$LOG_FILE"

# Run the training script (adjust the command as needed)
python train_split.py \
  -M gecc \
  --fuzziness "$FUZZINESS" \
  --rep_fuzz "$REP_FUZZ" \
  --agg_alpha "$ALPHA" \
  --agg_beta "$BETA" \
  --agg_gamma "$GAMMA" \
  --si "$SI" \
  -D "$DATASET" \
  --eval_wd "$EVAL_WD" \
  --lr "$LR" \
  --eval_epochs "$EPOCHS" \
  >> "$LOG_FILE" 2>&1

echo "==== Finished Running ===="

