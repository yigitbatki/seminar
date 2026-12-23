"""Changes to the simulated tasks that no policy saw in training, for the robustness tests.

PerturbedEnv(env, name) wraps an environment from config.get_environment(fake_env=True):
  none          the training conditions
  light         much dimmer lights
  camera        front camera moved by 4 cm sideways and 3 cm up, and turned by 3 degrees
  floor         brown and green floor instead of the blue one
  object_color  green cube / blue fixture
  noise         Gaussian noise on the x, y, z actions (std 0.2 of the largest step; peg 0.1)
  push          the cube (or the hole) jumps to a new place once, just before the robot reaches it
  outside       start positions outside the training area
Everything random comes from fixed seeds, so every policy gets the same episodes. The scripted expert
solves nearly all episodes under noise, push and outside, so these stay solvable tasks.
"""
import gymnasium as gym
import mujoco
import numpy as np

import franka_sim.envs.panda_pick_gym_env as panda_pick
from experiments.sim_pick_cube import sim_env

PERTURBATIONS = ("none", "light", "camera", "floor", "object_color", "noise", "push", "outside")
ACTION_NOISE = {"pick_cube": 0.2, "peg_insert": 0.1}  # at 0.2 even the expert misses the 1 mm hole half the time
# How close the gripper (or the peg's tip) gets before the target jumps, and how far it jumps, in metres.
PUSH_TRIGGER = {"pick_cube": 0.06, "peg_insert": 0.03}
PUSH_DISTANCE = {"pick_cube": 0.08, "peg_insert": 0.04}


def _outside_positions(task, seed, n=1000):
    """Positions from the wide area that are not in the training area."""
    if task == "peg_insert":
        inner, outer = (np.asarray(sim_env.FIXTURE_RANGES[k]) for k in ("default", "wide"))
    else:
        inner, outer = (np.asarray(sim_env.CUBE_RANGES[k]["sampling"]) for k in ("default", "wide"))
    xy = np.random.default_rng(seed).uniform(*outer, size=(20 * n, 2))
    inside = np.all((xy >= inner[0]) & (xy <= inner[1]), axis=1)
    return xy[~inside][:n]


class PerturbedEnv(gym.Wrapper):
    def __init__(self, env, name, seed=1000):
        super().__init__(env)
        if name not in PERTURBATIONS:
            raise ValueError(f"unknown perturbation {name}, choose from {PERTURBATIONS}")
        self.name = name
        self.seed = seed
        self.base = env.unwrapped
        self.sim = self.base._env
        self.model, self.data = self.sim._model, self.sim._data
        m = self.model
        self._training = dict(  # undone by close_perturbation, so one env can serve all of them
            headlight=(m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy()), light=m.light_diffuse.copy(),
            cam_pos=m.cam_pos.copy(), cam_quat=m.cam_quat.copy(), mat=m.mat_rgba.copy(), geom=m.geom_rgba.copy(),
            bounds=panda_pick._CARTESIAN_BOUNDS, positions=self.base.cube_positions)
        if name == "light":
            m.vis.headlight.ambient[:] *= 0.4
            m.vis.headlight.diffuse[:] *= 0.4
            m.light_diffuse[:] *= 0.4
        elif name == "camera":
            cam = m.camera("front").id
            m.cam_pos[cam] += (0.0, 0.04, 0.03)
            turn, quat = np.zeros(4), np.zeros(4)
            mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), np.deg2rad(3.0))
            mujoco.mju_mulQuat(quat, turn, m.cam_quat[cam])
            m.cam_quat[cam] = quat
        elif name == "floor":
            # The material's colour multiplies the blue texture (0.1-0.2, 0.2-0.3, 0.3-0.4).
            m.mat_rgba[m.material("grid").id] = (2.2, 0.9, 0.5, 1.0)
        elif name == "object_color":
            if self.base.task == "peg_insert":
                for g in ("hole_wall_px", "hole_wall_nx", "hole_wall_py", "hole_wall_ny"):
                    m.geom_rgba[m.geom(g).id] = (0.1, 0.4, 0.9, 1.0)
            else:
                m.geom_rgba[m.geom("block").id] = (0.2, 0.7, 0.2, 1.0)
        elif name == "outside":
            self.base.cube_positions = _outside_positions(self.base.task, seed)
            if self.base.task == "pick_cube":  # let the arm reach there
                panda_pick._CARTESIAN_BOUNDS = np.asarray(sim_env.CUBE_RANGES["wide"]["cartesian"])
        self.restart()

    def restart(self):
        """Back to the first evaluation episode."""
        self.base._cube_rng_state = np.random.RandomState(self.seed).get_state()
        self.base._cube_index = 0
        self.rng = np.random.default_rng(self.seed)

    def close_perturbation(self):
        """Puts the training conditions back."""
        m, t = self.model, self._training
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = t["headlight"]
        m.light_diffuse[:], m.cam_pos[:], m.cam_quat[:] = t["light"], t["cam_pos"], t["cam_quat"]
        m.mat_rgba[:], m.geom_rgba[:] = t["mat"], t["geom"]
        panda_pick._CARTESIAN_BOUNDS, self.base.cube_positions = t["bounds"], t["positions"]

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self.pushed = False
        # Drawn every episode, so the pushes do not depend on what the policy did before.
        self._angles = self.rng.uniform(0, 2 * np.pi, size=100)
        return out

    def _target_xy(self):
        return (self.base.hole_top if self.base.task == "peg_insert" else self.base.block_pos)[:2].copy()

    def _push(self):
        """Moves the target by PUSH_DISTANCE in a random direction that stays inside the training area."""
        peg = self.base.task == "peg_insert"
        tip = self.base.peg_tip if peg else self.base.tcp_pos
        target = self.base.hole_top if peg else self.base.block_pos
        if peg and tip[2] < target[2] + 0.005:
            return  # already in the hole: too late to move it
        if not peg and target[2] - self.base.z_init > 0.005:
            return
        if np.linalg.norm(tip - target) > PUSH_TRIGGER[self.base.task]:
            return
        low, high = np.asarray(self.base._fixture_xy if peg else sim_env.CUBE_RANGES["default"]["sampling"])
        old = self._target_xy()
        for angle in self._angles:
            new = old + PUSH_DISTANCE[self.base.task] * np.array([np.cos(angle), np.sin(angle)])
            if np.all((new >= low) & (new <= high)):
                break
        else:
            return
        if peg:
            self.model.body_pos[self.base._fixture_id][:2] = new
        else:
            joint = self.data.jnt("block")
            joint.qpos[:3] = (*new, self.sim._block_z)
            joint.qpos[3:] = (1, 0, 0, 0)
            joint.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.pushed = True

    def step(self, action):
        if self.name == "noise":
            action = np.array(action, dtype=np.float32)
            action[:3] = np.clip(action[:3] + self.rng.normal(0.0, ACTION_NOISE[self.base.task], size=3), -1.0, 1.0)
        elif self.name == "push" and not self.pushed:
            self._push()
        return self.env.step(action)
