#!/bin/bash
#SBATCH --account=orion
#SBATCH --partition=orion --qos=normal
#SBATCH --time=72:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G  

# only use the following on partition with GPUs
#SBATCH --gres=gpu:a6000:1

#SBATCH --job-name="pose_estimation"
#SBATCH --output=slurm_output/%j.out

# only use the following if you want email notification
###########SBATCH --mail-user=yangyou@stanford.edu
###########SBATCH --mail-type=ALL

# list out some useful information (optional)
echo "SLURM_JOBID="$SLURM_JOBID
echo "SLURM_JOB_NODELIST"=$SLURM_JOB_NODELIST
echo "SLURM_NNODES"=$SLURM_NNODES
echo "SLURMTMPDIR="$SLURMTMPDIR
echo "working directory = "$SLURM_SUBMIT_DIR

# sample process (list hostnames of the nodes you've requested)
NPROCS=`srun --nodes=${SLURM_NNODES} bash -c 'hostname' |wc -l`
echo NPROCS=$NPROCS
HOME=/orion/u/yangyou
nvidia-smi
CMD="/orion/u/yangyou/mambaforge/envs/torch2/bin/python $1 ${@:2}"
echo $CMD
$CMD
echo "Done"