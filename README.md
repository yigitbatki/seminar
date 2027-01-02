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
  stage lifts a weak offline policy (9% → 96%); pretrained Octo matters (scrambled weights: 32% vs 97%, 2 seeds).
- **Not reproduced:** ConRFT's large lead over HIL-SERL at a short budget. In my runs HIL-SERL is ahead
  until about 15k online steps and the two are level afterwards; with offline training counted, HIL-SERL
  reaches 80% after 0.75 h vs 3.1 h.
- **Not supported:** removing ConRFT's online BC term did not cause a collapse (2 seeds), and the paper's weight 0.5 gave the same result as the released code's 0.1; Cal-QL
  pretraining gave no measurable benefit over plain BC as a starting point.
- ConRFT's frozen Octo features did not make it more robust: changed lighting or floor texture drop it
  to 0–14%, while HIL-SERL keeps 21–98%.

## How to rerun it
Everything runs either on **Google Colab** (no local install) or on a **Linux machine with an NVIDIA GPU**.
The setup scripts clone the upstream repositories at pinned commits and apply my patches, so nothing
upstream is copied into this repository.

### On Colab (recommended)
Open a notebook straight from GitHub (File → Open notebook → GitHub → `yigitbatki/seminar`), pick a GPU
runtime with High RAM (L4 or A100; not G4, whose Blackwell GPU does not work with the pinned jax 0.4.20 / CUDA 11),
and *Run all*. Runs are stored in your Google Drive under `MyDrive/hilserl-runs/`; after a disconnect,
*Run all* again with the same run name and it resumes.

| Step | Notebook | Time on an L4 |
|---|---|---|
| 1. HIL-SERL: install, 20 demos, one 30k-step training run, evaluation, video | `hilserl/HILSERL_sim_colab.ipynb` | ~15 min install and demos + ~2 h per run |
| 2. ConRFT: Octo memory test, offline Cal-ConRFT (20k), online HIL-ConRFT (30k), evaluation (needs the demos of step 1 in Drive) | `conrft-sim/ConRFT_sim_colab.ipynb` | ~2 h offline + ~2.7 h online per run |
| 3. Tables and figures from all finished runs (CPU runtime) | `report/Report_analysis_colab.ipynb` | a few minutes |

For a quick check that everything installs and trains, set the notebook's target env steps to a few
thousand: the learning curves start rising after about 5k (peg) to 10k (cube) online steps.

### On a Linux GPU machine
See `hilserl/README.md` and `conrft-sim/README.md`. In short:
```bash
git clone https://github.com/yigitbatki/seminar.git seminar-repo
bash seminar-repo/hilserl/setup.sh ~/hilserl-work          # HIL-SERL: clone at pinned commits, patch, install
bash seminar-repo/conrft-sim/setup.sh gpu ~/conrft-sim-work  # ConRFT
```
HIL-SERL trains on a 6 GB laptop GPU; ConRFT's offline stage needs more than 6 GB of GPU memory.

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
