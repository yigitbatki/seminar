#!/usr/bin/env bash
# One-time setup on a Linux machine with an NVIDIA GPU, no root needed.
# Run it where there is internet access (on many clusters: the login node). It
#   1. installs HIL-SERL and ConRFT (each clones the upstream code at pinned commits into $BASE),
#   2. downloads Octo-small and T5 into $HF_HOME, so compute nodes can run offline,
#   3. records the 20 base demos into $DRIVE_ROOT/demos (needs a GPU or MUJOCO_GL=osmesa; skip with SKIP_DEMOS=1).
# usage: bash cluster/setup.sh            (DEVICE=cpu for a CPU-only plumbing test)
set -euo pipefail
source "$(dirname "$0")/env.sh"
DEVICE=${DEVICE:-gpu}
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v rsync >/dev/null 2>&1 || { echo "rsync is missing: ask the admins or install it with conda"; exit 1; }

bash "$SEMINAR_REPO/hilserl/setup.sh" "$WORKDIR"
bash "$SEMINAR_REPO/conrft-sim/setup.sh" "$DEVICE" "$CONRFT_WORKDIR"

# HIL-SERL's pretrained ResNet-10 (otherwise downloaded on first use, which fails on an offline node).
mkdir -p "$HOME/.serl"
[ -s "$HOME/.serl/resnet10_params.pkl" ] || curl -fL -o "$HOME/.serl/resnet10_params.pkl" \
  https://github.com/rail-berkeley/serl/releases/download/resnet10/resnet10_params.pkl

if [ "${CONRFT_TINY_OCTO:-0}" != 1 ]; then
  "$CONRFT_WORKDIR/.venv/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("rail-berkeley/octo-small", "t5-base"):
    print("downloaded", snapshot_download(repo))
PY
fi

if [ "${SKIP_DEMOS:-0}" != 1 ] && ! ls "$DRIVE_ROOT"/demos/sim_pick_cube_20_demos_*.pkl >/dev/null 2>&1; then
  mkdir -p "$DRIVE_ROOT/demos"
  ( source "$WORKDIR/.venv/bin/activate" && cd "$WORKDIR/hil-serl/examples" \
    && rm -f demo_data/sim_pick_cube_20_demos_*.pkl && N_DEMOS=20 bash experiments/sim_pick_cube/run_record_demos.sh )
  cp "$(ls "$WORKDIR"/hil-serl/examples/demo_data/sim_pick_cube_20_demos_*.pkl | tail -1)" "$DRIVE_ROOT/demos/"
fi
echo "setup done; base demos: $(ls "$DRIVE_ROOT"/demos/sim_pick_cube_20_demos_*.pkl 2>/dev/null || echo 'not recorded yet')"
