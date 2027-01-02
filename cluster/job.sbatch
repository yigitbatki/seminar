#!/usr/bin/env bash
# Optional SLURM job that runs one queue. Adjust the #SBATCH lines to your cluster (partition,
# account, GPU type, time limit), then:   sbatch cluster/job.sbatch cluster/queues/cube_main.json
# When the time limit ends a job, submit the same command again: finished runs are skipped and the
# interrupted one resumes from its last checkpoint.
#SBATCH --job-name=hil-sim
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
# Run from the repository root (sbatch keeps the submission directory as the working directory).
# Use node-local scratch for running runs if the cluster has it; finished runs are copied to DRIVE_ROOT.
[ -n "${TMPDIR:-}" ] && export LOCAL_ROOT=${LOCAL_ROOT:-$TMPDIR/seminar-scratch}
OFFLINE=${OFFLINE:-1} bash cluster/run_queue.sh "${1:?give a queue file}"
