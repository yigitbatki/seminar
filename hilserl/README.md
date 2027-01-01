# HIL-SERL in simulation

This folder runs HIL-SERL ([paper](https://arxiv.org/abs/2410.21845), [code](https://github.com/rail-berkeley/hil-serl)) on the shared MuJoCo task in `experiments/sim_pick_cube/` (cube lift or peg insertion). `setup.sh` clones the upstream code at pinned commits, applies my patches and copies the task in. The first command runs from the repository root.

## Quickstart
```bash
bash hilserl/setup.sh ~/hilserl-work            # clone, patch, copy, install
cd ~/hilserl-work/hil-serl/examples
source ~/hilserl-work/.venv/bin/activate && unset PYTHONPATH
N_DEMOS=20 bash experiments/sim_pick_cube/run_record_demos.sh
export DEMO_PATH=$(ls $PWD/demo_data/sim_pick_cube_*.pkl | tail -1)
# short smoke test (learner + actor on one GPU):
MAX_ENV_STEPS=2000 MAX_MIN=20 bash ~/hilserl-work/smoke_test.sh smoke1
# or start them yourself in two shells:
XLA_PYTHON_CLIENT_MEM_FRACTION=.72 bash experiments/sim_pick_cube/run_learner.sh
XLA_PYTHON_CLIENT_MEM_FRACTION=.15 bash experiments/sim_pick_cube/run_actor.sh
```
Long run that can be stopped and resumed (re-run the same command to continue):
```bash
DEMO_PATH=... RUN_DIR=~/hilserl-runs/run1 SYNC_DIR=/path/to/backup/run1 TARGET_ENV_STEPS=30000 \
  bash ~/seminar-repo/hilserl/run_training.sh
```
On Colab, open `hilserl/HILSERL_sim_colab.ipynb` (GPU runtime: L4 or A100, High RAM) and *Run all*; after a
disconnect, *Run all* again with the same `RUN_NAME`. G4 (Blackwell) does not work with jax 0.4.20 / CUDA 11.

Task settings: 2 cameras at 128×128 (`front`, `wrist`), 7-D actions with a learned gripper
(`single-arm-learned-gripper`, grasp DQN critic), reward 1 on success and 0 otherwise, episode ends on
success or after 100 steps, frozen pretrained ResNet-10 encoder, RLPD with 50/50 demo/online batches.
Environment variables: `HILSERL_SIM_MODE` (`demo`/`online`), `HILSERL_SIM_INTERVENE_PROB` (0.2),
`HILSERL_SIM_BUFFER` (20000), `HILSERL_SIM_BATCH_SIZE` (256), `HILSERL_SIM_CKPT_PERIOD` (2000),
`HILSERL_SIM_EPISODE_LOG` (CSV path), `HILSERL_SIM_HZ` (10).

Experiment settings (defaults = run 2): `HILSERL_SIM_SEED` (42; cube positions, expert and networks),
`HILSERL_SIM_CUBE_RANGE` (`default` x 0.25–0.55 m, y ±0.25 m; `wide` x 0.25–0.60 m, y ±0.32 m, 1.5x the
area, limited by the front camera's view and by the arm not reaching cubes right in front of its base),
`HILSERL_SIM_DISCOUNT` (0.97), `HILSERL_SIM_CTA_RATIO` (2), `HILSERL_SIM_ENCODER` (`resnet-pretrained` |
`resnet`), `HILSERL_SIM_EXPERT_NOISE` (0.1), `HILSERL_SIM_TAKEOVER_STEPS` (0 = to the end of the episode),
`HILSERL_SIM_TAKEOVER_WHEN` (`random` step | `stuck`: no progress for 10 steps),
`HILSERL_SIM_LIFT_HEIGHT` (0.1), `HILSERL_SIM_MAX_EPISODE_STEPS` (100). In the notebook they are cell 1
settings, or per-entry overrides in the experiment queue (cell 9).

`HILSERL_SIM_TASK` (`pick_cube`) selects the task; both methods share it. `peg_insert` mirrors
HIL-SERL's pregrasped insertion tasks: a 20 x 20 mm peg held in the gripper goes 20 mm into a 22 x 22 mm
hole whose position changes each episode (x 0.45–0.55 m, y ±0.10 m; `wide`: x 0.40–0.60 m, y ±0.20 m). Actions move at most 2 cm, the
grasp entry has no effect, and 0.1 s of simulated time passes per step. It records its own demos, with
expert noise 0.05.

`HILSERL_SIM_HZ` caps the actor at 10 env steps/s, the real Franka's control rate. On a fast GPU the
uncapped simulator (~80 steps/s on a Colab L4) would outrun the learner and leave far fewer gradient
updates per env step than in the paper; the cap keeps it near one. Set it to 0 to disable (demo
recording runs uncapped).

The cap only helps while the learner keeps up with it, so on a slower runtime the ratio still drops.
`HILSERL_SIM_UTD` (1, 0 = off) adds a lock: the actor waits whenever it is more than
`HILSERL_SIM_UTD_SLACK` (500, keep it above `training_starts`) env steps ahead of learner updates / UTD.
It holds the actor back only;
it does not stop a faster learner from going above the ratio. ConRFT's online stage uses the same lock.
Queue setting `UTD`; the results table shows it (runs without it as "UTD unlocked") and the measured
ratio, final learner checkpoint / env steps.
