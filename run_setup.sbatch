#!/bin/bash
#SBATCH --job-name=sdpe_dataset_prep
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/setup_%j.out
#SBATCH --error=logs/setup_%j.err

echo "=== Slurm Job Started: $(date) ==="
echo "Running on node: $(hostname)"

# Navigate to project directory
cd /scratch/ak91155/SAPDC

# Ensure logs directory exists
mkdir -p logs

# Execute the setup script safely
chmod +x setup_environment.sh
./setup_environment.sh

echo "=== Slurm Job Completed: $(date) ==="