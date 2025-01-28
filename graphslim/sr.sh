#!/bin/bash --login
#SBATCH --time=2:00:00             # limit of wall clock time - how long the job will run (same as -t)
#SBATCH --nodes=1                 # number of different nodes - could be an exact number or a range of nodes (same as -N)
#SBATCH --ntasks=1                  # number of tasks - how many tasks (nodes) that you require (same as -n)
#SBATCH --cpus-per-task=8           # number of CPUs (or cores) per task (same as -c)
#SBATCH --gres=gpu:k80:1
#SBATCH --mem=20G            # memory required per allocated CPU (or core) - amount of memory (in bytes)
#SBATCH --job-name flickr   # you can give your job a name for easier identification (same as -J)

export PATH="/mnt/home/yangji73/simon/miniconda3/bin:$PATH"
source ~/.bashrc
conda activate pygc

echo '====start running===='
python train_all.py --method doscondx --reduction_rate 0.001 --dataset reddit --agg_alpha 0.4 --agg_beta 0.2 --agg_gamma 0.4 --fuzziness 1 --init clustering --epochs 0 --lr_y 0.0 --outer_loop 1 --lr_feat 1e-2 --eloss CE --ewd 5e-4 --dm --dropout 0.5 --dis_metric l1 $1
echo '=====end======='
