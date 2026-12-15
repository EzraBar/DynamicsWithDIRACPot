#!/bin/bash
# 
#SBATCH --job-name=test2
#SBATCH --output=res_%j.txt
##SBATCH --ntasks=5
##SBATCH --nodes=1
#SBATCH --cpus-per-task=13
#SBATCH --threads-per-core=1
#SBATCH --exclusive
#SBATCH -A ronnie-account
#SBATCH -p ronnieq 
#SBATCH --mem=1500000
#SBATCH -o slurm-%j.out-%N # optional, name of the stdout, using the job number (%j) and the first node (%N)
#SBATCH -e slurm-%j.err-%N # optional, name of the stderr, using job and first node values
ulimit -f unlimited
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PATH=~/anaconda3/bin:$PATH
python3 main.py  
