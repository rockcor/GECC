#!/bin/bash --login
#SBATCH --time=2:00:00             # limit of wall clock time - how long the job will run (same as -t)
#SBATCH --nodes=1                 # number of different nodes - could be an exact number or a range of nodes (same as -N)
#SBATCH --ntasks=1                  # number of tasks - how many tasks (nodes) that you require (same as -n)
#SBATCH --cpus-per-task=8           # number of CPUs (or cores) per task (same as -c)
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G            # memory required per allocated CPU (or core) - amount of memory (in bytes)
#SBATCH --job-name products   # you can give your job a name for easier identification (same as -J)
#SBATCH --account=wang-compbio       # you can give your job a name for easier identification (same as -J)

export PATH="/mnt/scratch/yangji73/anaconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

echo '====start running===='
python train_split.py --method gcond --dataset ogbn-arxiv --aggpreprocess --si 1+2+3+4+5
echo '=====end======='
