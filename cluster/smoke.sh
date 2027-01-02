#!/usr/bin/env bash
# ~15 minute check on a GPU that installation, demos, training, checkpoints and evaluation all work,
# for both methods. Checkpoints are saved more often than in real runs so the short runs have one.
# usage: bash cluster/smoke.sh       (results in $DRIVE_ROOT/smoke_*; delete them to run it again)
set -euo pipefail
export HILSERL_SIM_CKPT_PERIOD=${HILSERL_SIM_CKPT_PERIOD:-100} CONRFT_SIM_CKPT_PERIOD=${CONRFT_SIM_CKPT_PERIOD:-100}
bash "$(dirname "$0")/run_queue.sh" "${1:-$(dirname "$0")/queues/smoke.json}"
