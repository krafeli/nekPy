#!/bin/bash
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --partition=cpu-clx:test
#SBATCH --ntasks-per-node=96
#SBATCH --output=log.txt
#SBATCH --error=errlog.txt
#SBATCH --account=hbi00065

CORES_PER_NODE=192
NCORES=$((${SLURM_JOB_NUM_NODES}*${CORES_PER_NODE}))

echo "Init Job ${SLURM_JOB_NAME} (PID ${SLURM_JOBID})"
date +"%Y-%m-%d %H:%M:%S"

cd $SLURM_SUBMIT_DIR
W_DIR=$(pwd)

echo "Allocated ${SLURM_JOB_NUM_NODES} nodes with ${NCORES} physical cores in total"
echo "List of nodes (hostnames): ${SLURM_JOB_NODELIST}"


echo "Change directory into ${W_DIR}"
cd $W_DIR

#export LD_LIBRARY_PATH=/sw/comm/openmpi/5.0.3/genoa.el9/gcc/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/sw/comm/openmpi/5.0.3/clx.el9/gcc/lib:$LD_LIBRARY_PATH

srun python3 -u case_postprocessor.py

echo "Finished job $SLURM_JOBID on NHR:GENOA"
date +"%Y-%m-%d %H:%M:%S"
