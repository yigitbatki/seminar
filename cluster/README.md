# Running the experiments on your own GPU machine or cluster

These scripts run the same experiment queues as the Colab notebooks, on any Linux machine with an NVIDIA
GPU: a workstation, a shared server or a cluster node. They need **no root access**: everything goes into
one folder (`$BASE`, default `~/seminar-sim`), and Python 3.10 is fetched by `uv` into your home folder.
A SLURM job file is included as an optional extra; on other schedulers, run the same command inside your job.

## What the machine needs
| | Needed | Notes |
|---|---|---|
| OS | Linux x86_64 | macOS and Windows are not supported natively (Windows works through WSL2, see the main README) |
| GPU | NVIDIA, compute capability 5.2 to 9.0 (e.g. T4, V100, RTX 20xx-40xx, A100, L4, H100) | **Not Blackwell** (B100/B200, RTX 50xx): the pinned jax 0.4.20 uses CUDA 11 / cuDNN 8 |
| GPU memory | HIL-SERL: 8 GB (peak 5.6 GB measured on a 6 GB card). ConRFT: 24 GB tested (L4), 40 GB (A100) | ConRFT's offline stage does not fit in 6 GB; 16 GB cards are untested |
| NVIDIA driver | one that supports CUDA 11.8 (version 520 or newer) | The CUDA and cuDNN libraries come as pip wheels, so no CUDA module is needed |
| CPU cores | 8 recommended | learner, actor and simulator run in parallel |
| RAM | HIL-SERL 16 GB; ConRFT 32 GB or more recommended | Tested with 53 GB (Colab High RAM). With less than 40 GB the scripts halve the replay buffers automatically |
| Disk | about 15 GB for code, Python environments and models; up to 3 GB per running run; about 0.4 GB per finished run (all 43 runs: about 20 GB) | put `$BASE` on a file system with enough quota |
| Internet | during setup: github.com, pypi.org, storage.googleapis.com (jax wheels), astral.sh (uv), huggingface.co (Octo-small, T5) | training can run offline after setup (`OFFLINE=1`, the SLURM job's default) |
| Tools | `git`, `curl`, `rsync`, `bash` | the NVIDIA driver's EGL library (`libEGL_nvidia.so`, part of the normal driver install) for GPU rendering |

## Steps
```bash
git clone https://github.com/yigitbatki/seminar.git && cd seminar
export BASE=/path/with/space/seminar-sim      # optional, default ~/seminar-sim
bash cluster/setup.sh                          # once, where there is internet (e.g. the login node)
bash cluster/smoke.sh                           # ~15 min check that everything works on the GPU
bash cluster/run_queue.sh cluster/queues/cube_main.json
bash cluster/analyze.sh                        # tables and figures from all finished runs (CPU)
```
`setup.sh` installs both methods (the upstream code is cloned at pinned commits and patched), downloads
Octo-small, T5 and HIL-SERL's ResNet-10 weights, and records the 20 base demos with the scripted expert into
`$BASE/results/demos`. If the login node has no GPU, demo recording falls back to software rendering
(`MUJOCO_GL=osmesa`, needs Mesa's `libOSMesa`) or can be skipped with `SKIP_DEMOS=1`; the first queue then
records them on the GPU node.

With SLURM, adjust the `#SBATCH` lines in `cluster/job.sbatch` (partition, account, GPU type) and submit one
job per queue from the repository root:
```bash
sbatch cluster/job.sbatch cluster/queues/cube_main.json
```
All queues are resumable: finished runs (a `DONE` file in `$BASE/results/<run>`) are skipped, and an
interrupted run continues from its last checkpoint (at most about 1,000 steps are lost). When a job hits
its time limit, submit the same command again. Do not run the same queue file in two jobs at once.

## Queues
Each file in `queues/` is a JSON list of runs. Settings not listed are the defaults used in the results
(`hilserl/experiment_queue.py`, `DEFAULTS` and `CONRFT_DEFAULTS`). Hours are for one L4 GPU.

| Queue | Runs | Reproduces (results/RESULTS.md) | GPU hours |
|---|---|---|---|
| `smoke.json` (run it with `cluster/smoke.sh`) | 1k-step HIL-SERL run, short ConRFT offline + online run | nothing, only checks the setup | ~0.5 |
| `cube_main.json` | HIL-SERL seeds 42-44 and without takeovers; ConRFT SFT, Cal-ConRFT and HIL-ConRFT seeds 42-44 | section 1 and 2 (cube) | ~27 |
| `peg_main.json` | HIL-SERL peg seeds 42/43 and without takeovers; ConRFT peg seeds 42/43 | section 1 and 2 (peg) | ~20 |
| `conrft_ablations.json` | HG-DAgger, start from SFT, no takeovers, scrambled Octo, peg online BC weight 0 and 0.5 | section 3; needs `cube_main` and `peg_main` finished first | ~40 |
| `takeover_timing.json` | HIL-SERL on the harder peg task, no help / random help / help when stuck, seeds 42-44 | section 5 | ~31 |

`cube_main`, `peg_main` and `takeover_timing` do not depend on each other and can run as three parallel
jobs. `bash cluster/robustness.sh` (section 4, ~4 h) tests the finished policies of `cube_main` and
`peg_main` under changed conditions. To run your own variant, copy a queue file and change or add settings
(the list of settings is in the docstring of `hilserl/experiment_queue.py`).

## Settings you may want to change
All paths and limits are environment variables read by `cluster/env.sh`; set them before running a script.
- `BASE`: root folder; `DRIVE_ROOT` (results, default `$BASE/results`), `LOCAL_ROOT` (running runs,
  default `$BASE/scratch`; the SLURM job uses `$TMPDIR` when the cluster sets it, and syncs to `DRIVE_ROOT`).
- `LEARNER_FRAC`, `ACTOR_FRAC`: share of GPU memory for ConRFT's learner and actor (chosen from the GPU size).
- `HILSERL_SIM_BUFFER`, `CONRFT_SIM_BUFFER`: replay buffer sizes (chosen from the RAM).
- `MUJOCO_GL`: `egl` (GPU rendering, default) or `osmesa` (CPU rendering, much slower).
- `OFFLINE=1`: no downloads during training (uses the models fetched by `setup.sh`).

## Troubleshooting
- `jax.devices()` prints only `CpuDevice`: the driver is too old for CUDA 11.8, or `LD_LIBRARY_PATH`
  points at another CUDA/cuDNN version. Unset it, or run `module purge` before the scripts.
- Rendering at only a few env steps/s: MuJoCo fell back to software rendering. Check that
  `libEGL_nvidia.so.0` exists on the node; `cluster/env.sh` points libglvnd at it without root.
- Out of GPU memory in ConRFT: lower `LEARNER_FRAC`/`ACTOR_FRAC` only if the card is larger than 24 GB;
  on smaller cards use a bigger GPU.
- A shell that sets `PYTHONPATH` (e.g. from ROS) breaks the environments; the scripts unset it.

## What was tested
On 2 January 2027 I ran `cluster/setup.sh` and a short queue (HIL-SERL, ConRFT offline and online) from a
fresh clone on a CPU-only Linux machine, with software rendering and a tiny stand-in Octo (`DEVICE=cpu
CONRFT_TINY_OCTO=1 MUJOCO_GL=osmesa`). All three runs trained, saved checkpoints, were evaluated and marked
finished, and `cluster/analyze.sh` installed its environment and ran. That checks installation, demo
recording, training, checkpointing, evaluation and the queue logic (the update-to-data lock was off for
this test, because a CPU learner is far too slow for it). The GPU path with the real Octo-small was used for all results (on Colab
L4/A100 with the same scripts underneath), but these cluster wrappers themselves have not been run on a GPU
cluster.
