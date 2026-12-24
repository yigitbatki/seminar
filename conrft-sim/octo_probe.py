"""What does ConRFT's policy see? Predicts the target's position from Octo's embedding of the images.

ConRFT's policy gets the camera images only through Octo's 384-d embedding, which its public code never
trains. This renders N random start states, embeds them with the pretrained and with the scrambled Octo
(octo_scramble.py), and fits a ridge regression from the embedding to the x, y position of the cube or the
hole on 80% of them. The error on the other 20% says how well the position can be read off the embedding.

usage (conrft venv active, from conrft/examples, like evaluate_conrft.py):
  python octo_probe.py --out octo_probe.json [--n 1000]
"""
import argparse
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["MPLBACKEND"] = "Agg"
os.environ["HILSERL_SIM_HZ"] = "0"
os.environ["CONRFT_OCTO_INIT"] = "pretrained"  # scrambled below, after the pretrained embeddings

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
parser.add_argument("--n", type=int, default=1000, help="number of start states")
parser.add_argument("--batch", type=int, default=20)
parser.add_argument("--workdir", default=os.environ.get("CONRFT_WORKDIR", os.path.expanduser("~/conrft-sim-work")))
args = parser.parse_args()

sys.path.insert(0, os.path.join(args.workdir, "conrft", "examples"))
import numpy as np  # noqa: E402
from octo.model.octo_model import OctoModel  # noqa: E402

from experiments.mappings import CONFIG_MAPPING  # noqa: E402
from experiments.sim_pick_cube.octo_scramble import scramble  # noqa: E402

config = CONFIG_MAPPING["sim_pick_cube"]()
env = config.get_environment(fake_env=True, stack_obs_num=2)
base = env.unwrapped
front, wrist, xy = [], [], []
for _ in range(args.n):
    obs, _ = env.reset(seed=None)
    front.append(np.asarray(obs["side_policy_256"]))
    wrist.append(np.asarray(obs["wrist_1"]))
    xy.append((base.hole_top if base.task == "peg_insert" else base.block_pos)[:2].copy())
xy = np.array(xy)


def embed(model):
    tasks = model.create_tasks(texts=[config.task_desc] * args.batch)
    out = []
    for i in range(0, args.n - args.batch + 1, args.batch):
        batch = {"image_primary": np.stack(front[i:i + args.batch]), "image_wrist": np.stack(wrist[i:i + args.batch]),
                 "timestep_pad_mask": np.ones((args.batch, 2), dtype=bool)}
        out.append(np.asarray(model.sample_transformer(batch, tasks))[:, -1])
    return np.concatenate(out).reshape(-1, out[0].shape[-1])


def probe(x, y):
    """Median and 90th percentile error in cm on held-out states; the ridge strength is picked on a validation split."""
    a, b = int(0.64 * len(x)), int(0.8 * len(x))
    mean, sd = x[:b].mean(0), x[:b].std(0) + 1e-6
    x = (x - mean) / sd
    best = None
    for lam in 10.0 ** np.arange(-3, 5):
        def fit(n):
            c = y[:n].mean(0)
            return np.linalg.solve(x[:n].T @ x[:n] + lam * np.eye(x.shape[1]), x[:n].T @ (y[:n] - c)), c
        w, c = fit(a)
        error = np.linalg.norm(x[a:b] @ w + c - y[a:b], axis=1).mean()
        if best is None or error < best[0]:
            best = (error, *fit(b))
    error = 100 * np.linalg.norm(x[b:] @ best[1] + best[2] - y[b:], axis=1)
    return {"median_error_cm": float(np.median(error)), "p90_error_cm": float(np.percentile(error, 90))}


octo = OctoModel.load_pretrained(config.octo_path)
result = {"task": base.task, "states": args.n}
for name, model in (("pretrained", octo), ("scrambled", octo.replace(params=scramble(octo.params)))):
    x = embed(model)
    result[name] = {**probe(x, xy[: len(x)]), "embedding_spread": float((x.std(0) / (np.abs(x).mean() + 1e-9)).mean())}
b = int(0.8 * len(xy))
guess = 100 * np.linalg.norm(xy[b:] - xy[:b].mean(0), axis=1)
result["always_the_centre"] = {"median_error_cm": float(np.median(guess)), "p90_error_cm": float(np.percentile(guess, 90))}
with open(args.out, "w") as f:
    json.dump(result, f, indent=1)
print(json.dumps(result, indent=1), flush=True)
os._exit(0)  # skip MuJoCo's noisy EGL cleanup at exit
