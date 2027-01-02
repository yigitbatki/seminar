#!/usr/bin/env bash
# Tests finished policies under changed conditions (light, camera, floor, object colours, action noise,
# a pushed target, new start positions), without training. 100 episodes per condition; results in
# $DRIVE_ROOT/robustness/<run>/. Existing results are skipped, so it can be started again.
# usage: bash cluster/robustness.sh [RUN ...]     (default: the 9 runs in the results)
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ "${OFFLINE:-0}" = 1 ] && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUNS=("$@")
[ ${#RUNS[@]} -gt 0 ] || RUNS=(conrft_hil_s42 u1_s42 conrft_hil_s43 u1_s43 conrft_hil_s44 u1_s44 conrft_peg_hil_s42 peg_s42 peg_s43)
cd "$SEMINAR_REPO/hilserl"
"$WORKDIR/.venv/bin/python" -c 'import sys, experiment_queue as eq; eq.run_robustness(sys.argv[1:])' "${RUNS[@]}"
