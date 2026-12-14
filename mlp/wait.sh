#!/bin/bash
# Submit one job (only if none is queued) and block until it ends.
[ -n "$(squeue -h -u $USER -n mlp-prefill)" ] && { echo "a job is already queued"; exit 1; }
J=$(sbatch --parsable job.sh "$@") || exit 1
echo "job $J"
until [ -z "$(squeue -h -j $J 2>/dev/null)" ]; do sleep 20; done
cat logs/$J.out
