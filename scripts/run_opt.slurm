#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=cpu-clx
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --account=hbi00065
# Load your Python environment
source ~/.bashrc
export PYTHONUNBUFFERED=1
python3 -u surfOpt.py