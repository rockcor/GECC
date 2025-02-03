#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --account=a100v100
#SBATCH --partition=a10g-8-gm192-c192-m768

# Initialize Conda
conda init bash >/dev/null 2>&1
source ~/.bashrc
conda activate pygdgl

echo "==== Starting a100_test.sh ===="

# Run the training script with test parameters:
python train_split.py \
  -M gecc \
  -G 2 \
  --fuzziness 1.1 \
  --agg_alpha 0.9 \
  --agg_beta 0.8 \
  --agg_gamma 0.1 \
  --si 1 \
  -D cora\
  --eval_wd 0.00 \
  --lr 0.001 \
  --eval_epochs 600

echo "==== Finished a100_test.sh ===="
