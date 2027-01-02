# HIL-SERL vs ConRFT in simulation: reproduction and follow-up experiments

Code bonus for the TUM seminar on Robotics Science and Systems Intelligence (winter term 2026/27).
I reproduce two human-in-the-loop reinforcement learning methods for robot manipulation in simulation
instead of on a real Franka arm, compare them on the same tasks, and test several of their claims:

- **HIL-SERL**: Luo et al., *Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning* (2024). [paper](https://arxiv.org/abs/2410.21845), [code](https://github.com/rail-berkeley/hil-serl)
- **ConRFT**: Chen et al., *ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy* (2025). [paper](https://arxiv.org/abs/2502.05450), [code](https://github.com/cccedric/conrft)

**Results: [results/RESULTS.md](results/RESULTS.md)** (tables, figures, and which paper claims did or did not reproduce).

## What I did
1. **One shared simulated task for both methods.** Both papers need a real robot and a human with a
   SpaceMouse. I built a task on SERL's MuJoCo `franka_sim` Panda (`hilserl/experiments/sim_pick_cube/sim_env.py`)
   that both codebases use unchanged: camera images (front + wrist) and gripper state in, 7-D actions out,
   sparse success reward. A scripted expert with privileged state and action noise replaces the human:
   it records the 20 demos and takes over during online training (`info["intervene_action"]`), in a
   configurable share of episodes or only when the robot is stuck.
   Two tasks: **cube lift** (lift a randomly placed cube by 10 cm) and **peg insertion**
   (a 20 mm peg into a 22 mm hole, about 1 mm clearance per side, randomly placed).
2. **Ported ConRFT to this task.** ConRFT's public code only ships real-robot configs. I wrote a sim
   config (`conrft-sim/experiments/sim_pick_cube/config.py`) and patches (`conrft-sim/apply_patches.py`)
   for two broken imports, an extra GPU copy of the agent, a guaranteed final pretraining checkpoint
   and an HG-DAgger baseline flag (`--bc_demo_only`), plus GPU-memory fixes so the Octo agent fits on a Colab GPU.
3. **Made the comparison fair and the runs resumable.** Same cube/hole positions, expert, takeover rate,
   10 Hz control, online budget and 100 fixed test episodes for both methods; an update-to-data lock
   (`hilserl/utd_lock.patch`) so a fast GPU does not change the number of gradient updates per env step;
   checkpoints and replay buffers mirrored to Google Drive so a Colab disconnect only costs minutes.
4. **Ran 43 training runs** (both methods, 1–3 seeds per setting), a robustness test of the finished
   policies under 7 changed conditions, a linear probe of Octo's embedding, and an analysis script
   that computes all tables, confidence intervals and figures from the logs.

### Main findings (details and limits in [results/RESULTS.md](results/RESULTS.md))
- Both methods solve both tasks: cube HIL-SERL 88 ± 12% vs HIL-ConRFT 96 ± 2% (3 seeds, difference not
  conclusive), peg 100% vs 98.5% (2 seeds each); both policies finish about twice as fast as the scripted expert.
- **Reproduced:** RL clearly beats HG-DAgger with the same data (+68 points [50, 86]); ConRFT's online
  stage lifts a weak offline policy (9% → 96%).
- **Suggested, not conclusive:** pretrained Octo features matter for ConRFT's online stage (scrambled
  weights: 32% vs 97%, 2 seeds, one of which learned late and one never).
- **Not reproduced:** ConRFT's large lead over HIL-SERL at a short budget. In my runs HIL-SERL is ahead
  until about 15k online steps and the two are level afterwards; with offline training counted, HIL-SERL
  reaches 80% after 0.75 h vs 3.1 h.
- **Not supported:** removing ConRFT's online BC term did not cause a collapse (2 seeds), and the paper's weight 0.5 gave the same result as the released code's 0.1; Cal-QL
  pretraining gave no measurable benefit over plain BC as a starting point.
- ConRFT's frozen Octo features did not make it more robust: changed lighting or floor texture drop it
  to 0–14%, while HIL-SERL keeps 21–98%.

## How to rerun it
There are two routes. Both use the same scripts underneath and write runs in the same format, so the
analysis works on either.

- **Google Colab**: nothing to install, runs in the browser with the results in your Google Drive.
- **Your own GPU machine or cluster**: any Linux machine with an NVIDIA GPU, no root access needed,
  optional SLURM job. See [`cluster/README.md`](cluster/README.md) for the full requirements and steps.

The setup scripts clone the upstream repositories at pinned commits and apply my patches, so nothing
upstream is copied into this repository.

### What you need
| | HIL-SERL | ConRFT |
|---|---|---|
| GPU | NVIDIA, 8 GB or more (Colab T4 works) | NVIDIA, 24 GB tested (Colab L4), 40 GB (A100); does not fit in 6 GB, 16 GB untested |
| GPU generation | up to Hopper (H100); **not Blackwell** (B100/B200, RTX 50xx, Colab G4) because of the pinned jax 0.4.20 / CUDA 11 | same |
| RAM | 16 GB | 32 GB or more recommended (tested with 53 GB) |
| Disk | about 15 GB for both environments and models, plus up to 3 GB per running run and about 0.4 GB per finished run | |
| Time per run on an L4 | cube ~2 h, peg ~1.6-3.4 h | offline ~1.8 h, then online cube ~2.7 h, peg ~4.5 h |

All 43 runs take about 120 GPU hours in total. A smoke test takes about 15 minutes.

### Route 1: Google Colab
1. Open a notebook straight from GitHub: in Colab, *File → Open notebook → GitHub*, enter `yigitbatki/seminar`.
2. *Runtime → Change runtime type*: a GPU and **High RAM**. A T4 is enough for HIL-SERL and is on the free
   tier (slower, about as fast as a laptop RTX 3060). For ConRFT use an L4 or A100, which need Colab Pro or
   pay-as-you-go compute units. Do not pick G4.
3. *Runtime → Run all*. The notebook asks for access to your Google Drive. Runs are stored in
   `MyDrive/hilserl-runs/` (about 2.5 GB while a run is going, 0.35 GB once it is finished).
4. After a disconnect or the 24 h session limit, open the notebook again and *Run all*: finished runs are
   skipped and the current run resumes from its last checkpoint.

| Order | Notebook | What it does |
|---|---|---|
| 1 | `hilserl/HILSERL_sim_colab.ipynb` | installs HIL-SERL (~5 min), checks the GPU and simulator, records the 20 base demos, trains one run and evaluates it, records a video; cell 9 is the experiment queue |
| 2 | `conrft-sim/ConRFT_sim_colab.ipynb` | installs ConRFT, runs a short real-Octo memory and speed test, then its experiment queue (needs the demos from step 1 in Drive) |
| 3 | notebooks in `*/report-runs/` and `report/Robustness_test_colab.ipynb` | the follow-up experiments (table below) |
| 4 | `report/Report_analysis_colab.ipynb` (CPU runtime is enough) | all tables and figures from the finished runs in Drive |

For a quick check that everything installs and trains, set `TARGET_ENV_STEPS` in the first notebook to
2,000 (about 15 minutes with setup).

### Route 2: your own GPU machine or cluster
```bash
git clone https://github.com/yigitbatki/seminar.git && cd seminar
bash cluster/setup.sh                                  # once, needs internet (e.g. on the login node)
bash cluster/smoke.sh                                  # ~15 min check on the GPU
bash cluster/run_queue.sh cluster/queues/cube_main.json
bash cluster/analyze.sh                                # tables and figures (CPU)
# or, with SLURM:  sbatch cluster/job.sbatch cluster/queues/cube_main.json
```
The queue files in `cluster/queues/` hold exactly the runs behind the results (`cube_main`, `peg_main`,
`conrft_ablations`, `takeover_timing`); `cluster/robustness.sh` runs the robustness test. Details,
requirements and troubleshooting: [`cluster/README.md`](cluster/README.md). For single runs without the
queue, see `hilserl/README.md` and `conrft-sim/README.md`.

### What was tested from a clean start
On 2 January 2027 I cloned the repository fresh and ran `cluster/setup.sh` and a short queue
(HIL-SERL, then ConRFT offline and online, each with evaluation) on a CPU-only Linux machine, with software
rendering and a tiny stand-in for Octo. All three runs trained, saved checkpoints, were evaluated and finished. This checks the
installation, demo recording, training, checkpoints, evaluation and queue logic. It does not check GPU speed or memory, or the real Octo-small download. All
results were produced on Colab GPUs (L4/A100) with the same scripts underneath; the Colab notebooks were
used throughout the project but not re-run from scratch after the last changes, and the cluster wrappers
have not been run on a GPU cluster.

### Which notebook produced which result
| Result in RESULTS.md | Notebook (experiment queue) |
|---|---|
| 1. Main comparison, cube and peg; 2. short budgets | `hilserl/HILSERL_sim_colab.ipynb`, `conrft-sim/ConRFT_sim_colab.ipynb` |
| 3. Peg without online BC | `conrft-sim/report-runs/ConRFT_B_session1_peg_bc0.ipynb` |
| 3. HG-DAgger, start from SFT, no takeovers (seed 42) | `conrft-sim/report-runs/ConRFT_B_session2_cube_ablations.ipynb` |
| 3. HG-DAgger and start from SFT, seeds 43/44 | `conrft-sim/report-runs/ConRFT_C_cube_seeds43_44.ipynb` |
| 3. Scrambled Octo and the embedding probe | `conrft-sim/report-runs/ConRFT_D_scrambled_octo.ipynb` (`conrft-sim/octo_probe.py`) |
| 4. Robustness | `report/Robustness_test_colab.ipynb` |
| 5. Takeover timing | `hilserl/report-runs/HILSERL_D_takeover_timing.ipynb` |
| 1. ConRFT peg seed 43; 3. online BC weight 0 (seed 43) and 0.5 | `conrft-sim/report-runs/ConRFT_E_peg_bc_weight.ipynb` |
| All tables and figures | `report/Report_analysis_colab.ipynb` (`report/report_analysis.py`) |

Prepared but not run: `conrft-sim/report-runs/ConRFT_D_takeover_timing.ipynb` and
`conrft-sim/report-runs/ConRFT_C_peg_seed43.ipynb` (replaced by `ConRFT_E_peg_bc_weight.ipynb`).

## Use of AI tools
I used an AI assistant (Claude) to help write and debug the code and notebooks in this repository, to
start and monitor the Colab runs, and to run the analysis. I chose the experiments and checked the results.

## What is in this repository and what comes from upstream
This repository holds only the files written for this project: the simulated tasks and scripted expert,
the ConRFT sim config and patches, the HIL-SERL patches (`mappings.patch`, `utd_lock.patch`,
`resnet_scratch_encoder.patch`), setup, training, evaluation, video and analysis scripts, and the Colab notebooks.
The learning algorithms themselves (SAC/RLPD in HIL-SERL, the consistency policy and Cal-QL in ConRFT),
the Octo-small model and the `franka_sim` simulator come from the upstream repositories, which the setup
scripts clone at these commits:
`rail-berkeley/hil-serl` @ `c32939b`, `rail-berkeley/serl` @ `1fa2af7` (for `franka_sim`), and `cccedric/conrft` @ `a779fde`
and its Octo fork `cccedric/octo` @ `e454c7a`.

## Layout
| Path | What it is |
|---|---|
| `hilserl/setup.sh` | Clones `rail-berkeley/hil-serl` @ `c32939b` and `rail-berkeley/serl` @ `1fa2af7` (for `franka_sim`), applies `mappings.patch`, copies the task in, runs `install.sh` |
| `hilserl/experiments/sim_pick_cube/` | The task for HIL-SERL: `sim_env.py` (env, scripted expert, intervention and gripper-penalty wrappers, episode CSV log), `perturbations.py` (changed conditions for the robustness test), `config.py`, `run_*.sh` |
| `hilserl/mappings.patch` | Registers `sim_pick_cube`; makes the real-robot configs optional (they need `franka_env`) |
| `hilserl/install.sh`, `requirements-hilserl.txt` | Python 3.10 venv: jax 0.4.20 (CUDA 11), cuDNN 8.9.6.50, HIL-SERL's `serl_launcher`, `franka_sim` |
| `hilserl/smoke_test.sh` | Runs learner + actor together and stops after N env steps or N minutes |
| `hilserl/run_training.sh` | Resumable training: learner + actor, checkpoints and buffer dumps pruned and copied to a sync folder (e.g. Google Drive); re-running it continues from the latest checkpoint |
| `hilserl/record_video.py` | MP4 of a checkpoint's policy (or the scripted expert): 640x480 front view next to the policy's 128 px wrist camera, with episode, step and success overlaid |
| `hilserl/evaluate.py` | Evaluates a checkpoint without expert help on fixed evaluation cubes: sampled actions and the policy's mode, results as JSON; `--perturbations` tests it under changed conditions instead |
| `hilserl/experiment_queue.py`, `make_demo_set.py` | Runs a list of experiments (settings that differ from run 2) one after another with training, evaluation, `DONE` markers and resume; builds nested demo sets; `summarize()` makes the comparison table (Wilson 95% CIs) and overlaid learning curves; `run_robustness()` tests finished policies without training |
| `hilserl/report-runs/` | Colab notebook for the takeover-timing study: no help, help at random times, help when the robot is stuck, on a harder peg task |
| `hilserl/HILSERL_sim_colab.ipynb` | The whole HIL-SERL pipeline on Colab (L4/A100 recommended), with the run kept in Google Drive so a disconnect only costs the steps since the last checkpoint |
| `conrft-sim/` | ConRFT (Octo-small backbone) on the shared task: `setup.sh` (pinned clones, `apply_patches.py`), resumable `run_conrft.sh`, `evaluate_conrft.py`, `octo_test.sh` and a Colab notebook. See `conrft-sim/README.md` |
| `conrft-sim/report-runs/` | Colab notebooks for the follow-up ConRFT runs: online BC off or at 0.5, HG-DAgger, SFT start, no takeovers, and their extra seeds; a scrambled Octo (no pretraining); takeover timing |
| `conrft-sim/octo_probe.py` | How well the cube or hole position can be read off Octo's embedding, pretrained vs scrambled |
| `cluster/` | Setup, experiment queues, robustness and analysis scripts for a Linux GPU machine or cluster (no root), with an optional SLURM job; see `cluster/README.md` |
| `results/` | `RESULTS.md` with all result tables and the paper-claim check; `figures/` with the analysis figures |
| `report/` | `Report_analysis_colab.ipynb` (CPU runtime) and `report_analysis.py`: tables with confidence intervals, learning speed and figures from all finished runs in Google Drive. `Robustness_test_colab.ipynb` (GPU): the trained policies of both methods under changed light, camera, colors, action noise, a jumping target and new start positions |
| `hilserl/cube_positions_from_demos.py` | Recovers each demo's cube position (run 2's demos predate seeded cubes), so ConRFT's demos can use the same 20 cubes |

## Setup notes

### Tested on
RTX 3060 Laptop GPU (6 GB), 16 CPU threads, Windows + WSL2 (Ubuntu, 7 GB RAM), driver 546.80, 24 Oct 2026.

| Step | HIL-SERL | ConRFT |
|---|---|---|
| GPU visible to jax | yes | yes |
| Scripted expert | 3/3 test episodes | 5/5 episodes, mean 60.6 steps |
| 20 demos | 5.5 min, 236 MB | 10.4 min, 1.19 GB (256 px images + Octo embeddings) |
| Training | learner + actor ran 2,092 env steps in 13.4 min; checkpoints saved | pretrain out of GPU memory (see below) |
| Speed | 2.7–2.8 env steps/s, ~2.7 learner updates/s (GPU ~99% busy) | — |
| Peak memory | 5.55 GB GPU (both processes), 5.2 GB RAM | — |

After 2k env steps the HIL-SERL policy had not succeeded on its own yet (0/17 non-intervened
episodes; all 6 expert takeovers succeeded), which is expected that early. At this speed 30k env steps
take about 3 h and 50k about 5 h.

### Known setup limits
- **ConRFT pretraining does not fit in 6 GB of GPU memory**, even at batch size 32. The Octo agent's
  train state carries the T5-base text encoder (its 32128×768 embedding shows up repeatedly in XLA's
  peak buffers), so memory is dominated by parameters and optimizer state, not by the batch. Use a GPU
  with more memory (for example Colab L4/A100).
- **Rendering under WSL2 is slow:** MuJoCo's EGL backend goes through WSL's D3D12 layer and takes about
  90 ms per 128×128 camera frame (physics takes 0.5 ms), which caps the actor at about 3 env steps/s.
  Mesa's llvmpipe is slower (~150 ms/frame). Native Linux EGL should be much faster.
- **GPU memory fractions:** with `XLA_PYTHON_CLIENT_PREALLOCATE=false`, the fraction is a hard cap. On a
  6 GB card the HIL-SERL learner needs `.72` at batch 256 (`.5` runs out of memory on the first update)
  and the actor `.15`. All `run_*.sh` scripts read `XLA_PYTHON_CLIENT_MEM_FRACTION` from the environment.
- **cuDNN:** jax 0.4.20+cuda11 needs cuDNN 8.x. Without the `nvidia-cudnn-cu11==8.9.6.50` pin, uv picks
  cuDNN 9 and jax silently falls back to the CPU.
- **RAM:** the HIL-SERL replay buffer holds about 0.1 MB per transition, so the default 20k capacity adds
  about 2 GB when full. With 7 GB in WSL2 use `HILSERL_SIM_BUFFER=10000` or raise the WSL memory limit.
- If your shell sets `PYTHONPATH` (for example from ROS), unset it before running the venv's Python.
