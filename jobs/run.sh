#!/bin/bash -l
#SBATCH --job-name=knn
#SBATCH --partition=rome
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# χρήση: sbatch --ntasks=64 --cpus-per-task=2 jobs/run.sh <data> <part> <thread 0|1> [aem]
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=$3
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
srun ./starter/knn $1 $2 $4
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
