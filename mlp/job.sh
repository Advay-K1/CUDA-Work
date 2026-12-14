#!/bin/bash
# One short single-H200 job. Usage: sbatch job.sh "<command>" ["<command>" ...]
#SBATCH --account=bcjw-delta-gpu
#SBATCH --partition=gpuH200x8-interactive
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:05:00
#SBATCH --job-name=mlp-prefill
#SBATCH --output=logs/%j.out
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit,memory.total --format=csv
nvidia-smi --query-gpu=clocks.sm,power.draw.instant,temperature.gpu,clocks_event_reasons.active --format=csv,noheader -lms 200 > logs/$SLURM_JOB_ID.smi &
SMI=$!
for c in "$@"; do echo "### $c"; timeout 100 $c 2>&1 || echo "EXIT $?"; done
kill $SMI
