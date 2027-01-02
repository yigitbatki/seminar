# Shared settings for the cluster scripts. Source it: `source cluster/env.sh`.
# Override any variable before sourcing, e.g. `export BASE=/scratch/$USER/seminar`.
SEMINAR_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SEMINAR_REPO
export BASE=${BASE:-$HOME/seminar-sim}               # everything this project writes goes below here
export WORKDIR=${WORKDIR:-$BASE/hilserl-work}        # HIL-SERL code + Python env (hilserl/setup.sh)
export CONRFT_WORKDIR=${CONRFT_WORKDIR:-$BASE/conrft-work}  # ConRFT code + Python env (conrft-sim/setup.sh)
export DRIVE_ROOT=${DRIVE_ROOT:-$BASE/results}       # finished runs, demos, evaluations (what Colab keeps in Drive)
export LOCAL_ROOT=${LOCAL_ROOT:-$BASE/scratch}       # running runs; may be node-local scratch, it is synced to DRIVE_ROOT
export HF_HOME=${HF_HOME:-$BASE/hf-cache}            # Octo-small and the T5 tokenizer/encoder, downloaded by cluster/setup.sh
export UV_CACHE_DIR=${UV_CACHE_DIR:-$BASE/uv-cache}
export PATH="$HOME/.local/bin:$PATH"                 # where the uv installer puts uv (no root needed)
mkdir -p "$BASE" "$DRIVE_ROOT" "$LOCAL_ROOT"

# Rendering. On an NVIDIA node MuJoCo renders with EGL on the GPU. Without root, point libglvnd at
# the NVIDIA EGL library with a vendor file in $BASE (the same fix the Colab notebooks install system-wide).
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-$MUJOCO_GL}
if [ "$MUJOCO_GL" = egl ] && [ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ] \
   && [ ! -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] && [ ! -e /etc/glvnd/egl_vendor.d/10_nvidia.json ]; then
  printf '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}\n' > "$BASE/10_nvidia.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="$BASE/10_nvidia.json"
fi

# GPU memory caps and replay-buffer sizes, chosen like the Colab notebooks do from the GPU and RAM.
GPU_MEM_GB=$( (nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || true) | head -1 | awk '{print int($1/1024)}')
RAM_GB=$(awk '/MemTotal/{print int($2/1024/1024)}' /proc/meminfo)
if [ -n "${SLURM_MEM_PER_NODE:-}" ]; then RAM_GB=$(( SLURM_MEM_PER_NODE / 1024 )); fi
export GPU_MEM_GB=${GPU_MEM_GB:-0} RAM_GB
if [ "$GPU_MEM_GB" -ge 39 ]; then LF=.5; AF=.3; else LF=.55; AF=.35; fi
export LEARNER_FRAC=${LEARNER_FRAC:-$LF} ACTOR_FRAC=${ACTOR_FRAC:-$AF}
if [ "$RAM_GB" -ge 40 ]; then export HILSERL_SIM_BUFFER=${HILSERL_SIM_BUFFER:-50000} CONRFT_SIM_BUFFER=${CONRFT_SIM_BUFFER:-20000}
else export HILSERL_SIM_BUFFER=${HILSERL_SIM_BUFFER:-20000} CONRFT_SIM_BUFFER=${CONRFT_SIM_BUFFER:-10000}; fi
export CONRFT_SIM_CKPT_PERIOD=${CONRFT_SIM_CKPT_PERIOD:-1000}
export MPLBACKEND=Agg
unset PYTHONPATH
