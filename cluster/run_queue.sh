#!/usr/bin/env bash
# Runs a queue of experiments (a JSON list, see cluster/queues/) one after another.
# Finished runs (a DONE file in $DRIVE_ROOT/<RUN_NAME>) are skipped and an interrupted run resumes from
# its last checkpoint, so the same command can simply be started again, e.g. after a job's time limit.
# usage: bash cluster/run_queue.sh cluster/queues/cube_main.json
set -euo pipefail
source "$(dirname "$0")/env.sh"
QUEUE=${1:?usage: run_queue.sh QUEUE.json}
# Compute nodes without internet: use the models downloaded by setup.sh.
[ "${OFFLINE:-0}" = 1 ] && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "no GPU visible"
echo "results in $DRIVE_ROOT, GPU fractions learner $LEARNER_FRAC / actor $ACTOR_FRAC, buffers $HILSERL_SIM_BUFFER / $CONRFT_SIM_BUFFER"
exec "$WORKDIR/.venv/bin/python" "$SEMINAR_REPO/hilserl/experiment_queue.py" "$QUEUE"
