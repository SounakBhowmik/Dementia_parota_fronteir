#!/bin/bash
#SBATCH -J dementia_superpod
#SBATCH --output=dementia.out
#SBATCH --error=dementia.err


#SBATCH --time=2-00:00:00



#SBATCH -c 10
#SBATCH -G 5
#SBATCH --mem=150gb
#SBATCH --ntasks=10

#SBATCH --mail-user sbhowmik@smu.edu
#SBATCH --mail-type=end


#SBATCH --cpus-per-task=10

#SBATCH -A hthapliyal_cy-qubit_0001

module load conda
conda activate def_pennylane_pytorch_env

python3 main.py
