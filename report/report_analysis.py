"""Tables and figures for the technical report, from the finished runs' logs (no GPU needed).

Reads <DRIVE_ROOT>/<run>/{results.json, settings.json, logs/episodes.csv} of the runs listed in
GROUPS, and <DRIVE_ROOT>/robustness/<run>/<perturbation>.json of the robustness tests.
Whatever does not exist yet is skipped, so the script can be re-run after every new run.

usage: python report_analysis.py DRIVE_ROOT OUT_DIR

Writes to OUT_DIR:
  runs.csv            one row per run: evaluation, learning speed, wall-clock, collapse
  groups.csv/.tex     mean over seeds per method and setting
  comparisons.csv     the report's comparisons with 95% confidence intervals
  budgets.csv         HIL-SERL and ConRFT at the same short training budget (online steps, or hours with offline training)
  robustness.csv      success of the finished policies under changed conditions, per run
  fig_cube, fig_peg, fig_budgets, fig_ablations, fig_takeovers, fig_robustness   (.pdf and .png, IEEE column width)

Definitions
  policy-alone success  success rate of the unsupervised training episodes (in logs from before the
                        "supervised" column: those without a takeover), over the last 20 of them
                        (undefined before there are 20)
  steps to 80%          env steps (all episodes count) when policy-alone success first reaches 80%
  lowest after 80%      lowest policy-alone success after that point; below 20% counts as a collapse
  expert steps          training steps in which the simulated human was in control
  online hours          time between logged episodes; gaps over 30 minutes (disconnects) are left out
  total hours           online hours plus the offline training before them (estimated from its number of
                        updates; 0 for HIL-SERL). This is compute time in simulation, not robot time.
"""
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

WINDOW = 20
THRESHOLD = 0.8
COLLAPSE = 0.2
BUDGETS = (5000, 10000, 20000, 30000)
# Training budgets at which the two methods are compared: online env steps, and total hours.
STEP_BUDGETS = {"cube": (5000, 7500, 10000, 12500, 15000, 20000, 30000), "peg": (3000, 5000, 7500, 10000, 15000, 20000, 30000, 50000)}
HOUR_BUDGETS = {"cube": (0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4), "peg": (0.5, 1, 1.5, 2, 2.5, 3, 4, 6)}
BUDGET_GROUPS = {"cube": ("cube_hilserl", "cube_conrft"), "peg": ("peg_hilserl", "peg_conrft")}
MAX_GAP_S = 30 * 60
PRETRAIN_STEPS_PER_S = 3.1  # ConRFT's offline speed on Colab, from the real-Octo test (L4) and the first queue (A100)

# key: (label, task, runs). HIL-SERL cube runs are the ones with the update-to-data ratio locked at 1.
GROUPS = {
    "cube_hilserl": ("HIL-SERL", "cube", ["u1_s42", "u1_s43", "u1_s44"]),
    "cube_hilserl_itv0": ("HIL-SERL, no takeovers", "cube", ["u1_itv0"]),
    "cube_sft": ("ConRFT offline, BC only (SFT)", "cube", ["conrft_sft_s42", "conrft_sft_s43", "conrft_sft_s44"]),
    "cube_cal": ("ConRFT offline, Cal-QL + BC", "cube", ["conrft_cal_s42", "conrft_cal_s43", "conrft_cal_s44"]),
    "cube_conrft": ("HIL-ConRFT", "cube", ["conrft_hil_s42", "conrft_hil_s43", "conrft_hil_s44"]),
    "cube_hgdagger": ("HG-DAgger (no RL)", "cube", ["conrft_hgdagger_s42", "conrft_hgdagger_s43", "conrft_hgdagger_s44"]),
    "cube_from_sft": ("HIL-ConRFT from SFT (no Cal-QL)", "cube",
                      ["conrft_hil_from_sft_s42", "conrft_hil_from_sft_s43", "conrft_hil_from_sft_s44"]),
    "cube_conrft_itv0": ("HIL-ConRFT, no takeovers", "cube", ["conrft_hil_itv0_s42"]),
    "cube_cal_scrambled": ("ConRFT offline, Octo not pretrained", "cube", ["conrft_cal_scrambled_s42", "conrft_cal_scrambled_s43"]),
    "cube_conrft_scrambled": ("HIL-ConRFT, Octo not pretrained", "cube", ["conrft_hil_scrambled_s42", "conrft_hil_scrambled_s43"]),
    "peg_hilserl": ("HIL-SERL", "peg", ["peg_s42", "peg_s43"]),
    "peg_hilserl_itv0": ("HIL-SERL, no takeovers", "peg", ["peg_itv0"]),
    "peg_cal": ("ConRFT offline, Cal-QL + BC", "peg", ["conrft_peg_cal_s42", "conrft_peg_cal_s43"]),
    "peg_conrft": ("HIL-ConRFT", "peg", ["conrft_peg_hil_s42", "conrft_peg_hil_s43"]),
    "peg_conrft_bc0": ("HIL-ConRFT, no online BC", "peg", ["conrft_peg_hil_bc0_s42", "conrft_peg_hil_bc0_s43"]),
    "peg_conrft_bc05": ("HIL-ConRFT, online BC weight 0.5", "peg", ["conrft_peg_hil_bc05_s42", "conrft_peg_hil_bc05_s43"]),
    # Harder peg task: the hole anywhere in a 4x larger area, 5 demos. "supervised" = half of the episodes.
    "hard_none": ("HIL-SERL, no takeovers", "hard peg", ["pegw5_none_s42", "pegw5_none_s43", "pegw5_none_s44"]),
    "hard_random": ("HIL-SERL, takeovers at random times", "hard peg", ["pegw5_random_s42", "pegw5_random_s43", "pegw5_random_s44"]),
    "hard_stuck": ("HIL-SERL, takeovers when stuck", "hard peg", ["pegw5_stuck_s42", "pegw5_stuck_s43", "pegw5_stuck_s44"]),
    "hard_cal": ("ConRFT offline, Cal-QL + BC", "hard peg", ["conrft_pegw5_cal_s42"]),
    "hard_conrft_none": ("HIL-ConRFT, no takeovers", "hard peg", ["conrft_pegw5_none_s42"]),
    "hard_conrft_stuck": ("HIL-ConRFT, takeovers when stuck", "hard peg", ["conrft_pegw5_stuck_s42"]),
}
# (question, group A, group B); the difference is A - B.
COMPARISONS = [
    ("ConRFT vs HIL-SERL, cube", "cube_conrft", "cube_hilserl"),
    ("ConRFT vs HIL-SERL, peg", "peg_conrft", "peg_hilserl"),
    ("RL vs imitation (HG-DAgger), both from SFT", "cube_from_sft", "cube_hgdagger"),
    ("Cal-QL vs SFT start, after online training", "cube_conrft", "cube_from_sft"),
    ("Cal-QL vs SFT, offline only", "cube_cal", "cube_sft"),
    ("Takeovers vs none, ConRFT cube", "cube_conrft", "cube_conrft_itv0"),
    ("Takeovers vs none, HIL-SERL cube", "cube_hilserl", "cube_hilserl_itv0"),
    ("Takeovers vs none, HIL-SERL peg", "peg_hilserl", "peg_hilserl_itv0"),
    ("Online BC vs none, ConRFT peg", "peg_conrft", "peg_conrft_bc0"),
    ("Online BC 0.1 vs 0.5, ConRFT peg", "peg_conrft", "peg_conrft_bc05"),
    ("Octo pretrained vs scrambled, ConRFT cube", "cube_conrft", "cube_conrft_scrambled"),
    ("Takeovers when stuck vs none, HIL-SERL hard peg", "hard_stuck", "hard_none"),
    ("Takeovers when stuck vs at random, HIL-SERL hard peg", "hard_stuck", "hard_random"),
    ("Takeovers when stuck vs none, ConRFT hard peg", "hard_conrft_stuck", "hard_conrft_none"),
    ("ConRFT vs HIL-SERL, hard peg, takeovers when stuck", "hard_conrft_stuck", "hard_stuck"),
]

PERTURBATIONS = {"none": "Training conditions", "light": "Dimmer light", "camera": "Camera moved", "floor": "Other floor color",
                 "object_color": "Other object color", "noise": "Action noise", "push": "Target jumps", "outside": "Outside training area"}
# The policies in the robustness tests: (method, group); one dot per seed.
ROBUST = {"cube": (("HIL-SERL", "cube_hilserl"), ("HIL-ConRFT", "cube_conrft")),
          "peg": (("HIL-SERL", "peg_hilserl"), ("HIL-ConRFT", "peg_conrft"))}

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def newcombe(k1, n1, k2, n2):
    """95% interval for p1 - p2 from the two Wilson intervals (Newcombe's method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    (l1, u1), (l2, u2) = wilson(k1, n1), wilson(k2, n2)
    d = p1 - p2
    return d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2)


def welch(a, b):
    """95% Welch t interval for mean(a) - mean(b) over seeds; None if there is no spread at all."""
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    if va + vb == 0:
        return None
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = stats.t.ppf(0.975, df) * math.sqrt(va + vb)
    d = np.mean(a) - np.mean(b)
    return d - half, d + half


def policy_curve(df):
    """(env steps, policy-alone success) at each unsupervised episode, from the 20th on."""
    own = df[df["supervised" if "supervised" in df else "intervened_steps"] == 0]
    y = own["succeed"].rolling(WINDOW).mean()
    keep = y.notna()
    return own["env_steps"][keep].to_numpy(), y[keep].to_numpy()


def hours_at(df, steps, offline_hours):
    """Total training hours when the run had done this many env steps (at the end of an episode)."""
    gaps = np.diff(df["time"].to_numpy(dtype=float), prepend=float(df["time"].iloc[0]))
    hours = offline_hours + np.where(gaps <= MAX_GAP_S, gaps, 0).cumsum() / 3600
    return hours[np.searchsorted(df["env_steps"].to_numpy(), steps)]


def value_at(x, y, step):
    """Curve value at the last episode that ended at or before step."""
    i = np.searchsorted(x, step, side="right") - 1
    return float(y[i]) if i >= 0 else float("nan")


def updates_per_step(drive, run, init_from, env_steps):
    """Final learner checkpoint per env step; ConRFT's online learner counts on from its offline run."""
    def last(name):
        ids = [p.rsplit("_", 1)[1] for p in glob.glob(f"{drive}/{name}/ckpt/checkpoint_*")]
        return max((int(i) for i in ids if i.isdigit()), default=None)
    end, start = last(run), last(init_from) if init_from else 0
    return None if end is None or start is None else (end - start) / env_steps


def load(drive):
    """Returns the per-run table and the episode logs of all finished runs in GROUPS."""
    rows, logs = [], {}
    for key, (label, task, runs) in GROUPS.items():
        for run in runs:
            path = f"{drive}/{run}/results.json"
            if not os.path.exists(path):
                print(f"skipping {run}: no results.json yet")
                continue
            res = json.load(open(path))
            settings_path = f"{drive}/{run}/settings.json"
            settings = json.load(open(settings_path)) if os.path.exists(settings_path) else {}
            m, n = res["stochastic"], res["episodes"]
            lo, hi = wilson(m["successes"], n)
            row = {"group": key, "method": label, "task": task, "run": run, "seed": settings.get("SEED"),
                   "successes": m["successes"], "episodes": n, "success": m["successes"] / n, "ci_low": lo, "ci_high": hi,
                   "steps_to_success": m["mean_steps_to_success"]}
            offline = settings.get("STAGE") == "pretrain" or bool(settings.get("INIT_FROM"))
            row["offline_hours_est"] = settings.get("PRETRAIN_STEPS", 20000) / PRETRAIN_STEPS_PER_S / 3600 if offline else 0.0
            csv = f"{drive}/{run}/logs/episodes.csv"
            if settings.get("STAGE") != "pretrain" and os.path.exists(csv):
                df = pd.read_csv(csv).dropna()
                df["env_steps"] = df["length"].cumsum()
                logs[run] = df
                x, y = policy_curve(df)
                total = int(df["env_steps"].iloc[-1])
                gaps = np.diff(df["time"].to_numpy(dtype=float))
                reached = np.flatnonzero(y >= THRESHOLD)
                row.update({
                    "env_steps": total,
                    "takeover_rate": float((df["intervened_steps"] > 0).mean()),
                    "expert_steps": int(df["intervened_steps"].sum()),
                    "updates_per_env_step": updates_per_step(drive, run, settings.get("INIT_FROM"), total),
                    "online_hours": gaps[gaps <= MAX_GAP_S].sum() / 3600,
                    "disconnects": int((gaps > MAX_GAP_S).sum()),
                    "steps_to_80": int(x[reached[0]]) if len(reached) else None,
                    "lowest_after_80": float(y[reached[0]:].min()) if len(reached) else None,
                })
                row["total_hours_to_80"] = (float(hours_at(df, row["steps_to_80"], row["offline_hours_est"]))
                                            if len(reached) else None)
                row["collapsed"] = bool(row["lowest_after_80"] < COLLAPSE) if len(reached) else None
                for b in BUDGETS:
                    row[f"success_at_{b // 1000}k"] = value_at(x, y, b)
            rows.append(row)
    if not rows:
        raise SystemExit(f"no finished runs from GROUPS in {drive}")
    return pd.DataFrame(rows), logs


def group_table(runs):
    """Mean over seeds (and standard deviation of the success rate) for each method and setting."""
    out = []
    for key in GROUPS:
        g = runs[runs["group"] == key]
        if g.empty:
            continue
        row = {"task": g["task"].iloc[0], "method": g["method"].iloc[0], "seeds": len(g),
               "success_mean": g["success"].mean(), "success_sd": g["success"].std(ddof=1) if len(g) > 1 else None,
               "steps_to_success": g["steps_to_success"].mean()}
        for c in ("steps_to_80", "expert_steps", "online_hours", "offline_hours_est", "updates_per_env_step"):
            row[c] = pd.to_numeric(g[c]).mean() if c in g and g[c].notna().any() else None
        # steps_to_80 averages only the runs that got there
        row["reached_80"] = f"{int(g['steps_to_80'].notna().sum())}/{len(g)}" if row["online_hours"] is not None else None
        row["collapsed"] = f"{int((g['collapsed'] == True).sum())}/{len(g)}" if row["online_hours"] is not None else None  # noqa: E712
        out.append(row)
    return pd.DataFrame(out)


def budget_table(runs, logs):
    """Policy-alone success of HIL-SERL and ConRFT after the same amount of training.

    A run that ended before the budget keeps its last value. Empty: no 20 policy-alone episodes yet
    (for ConRFT's total hours also: still in offline training).
    """
    out = []
    for task, keys in BUDGET_GROUPS.items():
        groups = [[r for r in runs[runs["group"] == k].itertuples() if r.run in logs] for k in keys]
        if not all(groups):
            continue

        def rows(budget_type, budgets, axis):
            for b in budgets:
                a, c = [[100 * value_at(*axis(r), b) for r in g] for g in groups]
                row = {"task": task, "budget_type": budget_type, "budget": b, "hilserl_mean": np.mean(a), "conrft_mean": np.mean(c),
                       "difference": np.mean(c) - np.mean(a), "ci_low": None, "ci_high": None,
                       "hilserl_seeds": " / ".join(f"{v:.0f}" for v in a), "conrft_seeds": " / ".join(f"{v:.0f}" for v in c)}
                if min(len(a), len(c)) > 1 and not np.isnan(a + c).any():
                    row["ci_low"], row["ci_high"] = welch(c, a) or (None, None)
                out.append(row)

        def by_hours(r):
            x, y = policy_curve(logs[r.run])
            return hours_at(logs[r.run], x, r.offline_hours_est), y

        rows("online env steps", STEP_BUDGETS[task], lambda r: policy_curve(logs[r.run]))
        rows("total hours", HOUR_BUDGETS[task], by_hours)
        for name, column in (("online env steps to 80%", "steps_to_80"), ("total hours to 80%", "total_hours_to_80")):
            a, c = [[getattr(r, column) for r in g] for g in groups]
            if pd.isna(a + c).any():
                continue
            fmt = ".0f" if column == "steps_to_80" else ".2f"
            row = {"task": task, "budget_type": name, "hilserl_mean": np.mean(a), "conrft_mean": np.mean(c),
                   "difference": np.mean(c) - np.mean(a),
                   "hilserl_seeds": " / ".join(f"{v:{fmt}}" for v in a), "conrft_seeds": " / ".join(f"{v:{fmt}}" for v in c)}
            if min(len(a), len(c)) > 1:
                row["ci_low"], row["ci_high"] = welch(c, a) or (None, None)
            out.append(row)
    return pd.DataFrame(out)


def robustness_table(drive, runs):
    """One row per finished policy and perturbation; "none" comes from the run's own evaluation."""
    out = []
    for task, methods in ROBUST.items():
        for method, key in methods:
            for r in runs[runs["group"] == key].itertuples():
                for name in PERTURBATIONS:
                    path = f"{drive}/{r.run}/results.json" if name == "none" else f"{drive}/robustness/{r.run}/{name}.json"
                    if not os.path.exists(path):
                        continue
                    res = json.load(open(path))
                    k, n = res["stochastic"]["successes"], res["episodes"]
                    lo, hi = wilson(k, n)
                    out.append({"task": task, "method": method, "run": r.run, "seed": r.seed, "perturbation": name,
                                "successes": k, "episodes": n, "success": k / n, "ci_low": lo, "ci_high": hi,
                                "steps_to_success": res["stochastic"]["mean_steps_to_success"]})
    table = pd.DataFrame(out)
    return table if len(table) and (table["perturbation"] != "none").any() else pd.DataFrame()


def comparison_table(runs):
    out = []
    for question, a, b in COMPARISONS:
        ga, gb = runs[runs["group"] == a], runs[runs["group"] == b]
        if ga.empty or gb.empty:
            continue
        d = ga["success"].mean() - gb["success"].mean()
        row = {"question": question, "A": GROUPS[a][0], "B": GROUPS[b][0], "seeds_A": len(ga), "seeds_B": len(gb),
               "success_A": ga["success"].mean(), "success_B": gb["success"].mean(), "difference": d}
        if len(ga) > 1 and len(gb) > 1:
            ci = welch(ga["success"], gb["success"])
            row["interval"] = "over seeds (Welch t)" if ci else "none: no spread between seeds"
        else:
            ci = newcombe(ga["successes"].sum(), ga["episodes"].sum(), gb["successes"].sum(), gb["episodes"].sum())
            row["interval"] = "test episodes only (one seed on a side): too narrow for a claim about the method"
        if ci:
            row.update({"ci_low": ci[0], "ci_high": ci[1]})
            if row["interval"].startswith("over seeds"):
                row["excludes_zero"] = bool(ci[0] > 0 or ci[1] < 0)
        out.append(row)
    return pd.DataFrame(out)


def write_tex(groups, path):
    """The group table as a LaTeX tabular (booktabs)."""
    def num(v, fmt):
        return "--" if v is None or pd.isna(v) else format(v, fmt)
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Task & Method & Seeds & Success (\%) & Steps & Steps to 80\% & Online (h) \\", r"\midrule"]
    for _, r in groups.iterrows():
        success = num(100 * r["success_mean"], ".0f")
        if not pd.isna(r["success_sd"]):
            success += rf" $\pm$ {100 * r['success_sd']:.0f}"
        to80 = "--" if pd.isna(r["steps_to_80"]) else f"{r['steps_to_80'] / 1000:.1f}k"
        lines.append(f"{r['task']} & {r['method']} & {r['seeds']} & {success} & {num(r['steps_to_success'], '.0f')} & "
                     f"{to80} & {num(r['online_hours'], '.1f')} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b5b5b5")
    ax.tick_params(colors=MUTED, labelsize=7, length=2)
    ax.set_axisbelow(True)


def _save(fig, out, name):
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _curve_axes(ax, x_max):
    _style(ax)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    ax.set_xlabel("Online env steps", fontsize=7.5, color=INK)


def fig_cube(runs, logs, out):
    """Mean learning curve per method with the single seeds behind it."""
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    grid = np.arange(0, 30001, 100)
    for key, color, style in (("cube_hilserl", BLUE, "-"), ("cube_conrft", ORANGE, "-"), ("cube_hgdagger", AQUA, "-")):
        names = [r for r in runs[runs["group"] == key]["run"] if r in logs]
        if not names:
            continue
        ys = []
        for run in names:
            x, y = policy_curve(logs[run])
            ys.append([value_at(x, y, s) for s in grid])
            if len(names) > 1:
                ax.plot(grid, ys[-1], color=color, lw=0.6, alpha=0.4)
        mean = np.mean(ys, axis=0)  # NaN until every seed has 20 policy-alone episodes
        ax.plot(grid, mean, color=color, lw=1.8, ls=style, label=f"{GROUPS[key][0]} ({len(names)} seed{'s' * (len(names) > 1)})")
    _curve_axes(ax, 30000)
    ax.set_ylabel("Policy-alone success (%)", fontsize=7.5, color=INK)
    ax.legend(fontsize=6.5, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, columnspacing=1.0,
              handlelength=1.4, labelcolor=INK)
    _save(fig, out, "fig_cube")


def fig_peg(runs, logs, out):
    """Every peg run on its own: the collapse is a property of single runs and disappears in a mean."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.1), sharey=True)
    panels = (("HIL-SERL", (("peg_hilserl", BLUE), ("peg_hilserl_itv0", AQUA))),
              ("HIL-ConRFT", (("peg_conrft", ORANGE), ("peg_conrft_bc0", "#6a4ce2"), ("peg_conrft_bc05", AQUA))))
    names = {"peg_hilserl": "with takeovers", "peg_hilserl_itv0": "no takeovers",
             "peg_conrft": "with online BC", "peg_conrft_bc0": "no online BC", "peg_conrft_bc05": "online BC 0.5"}
    for ax, (title, keys) in zip(axes, panels):
        for key, color in keys:
            for i, r in enumerate(runs[runs["group"] == key].itertuples()):
                if r.run in logs:
                    x, y = policy_curve(logs[r.run])
                    ax.plot(x, y, color=color, lw=1.3, ls=("-", "--", ":")[i % 3], label=f"{names[key]}, seed {r.seed}")
        _curve_axes(ax, 50000)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6.5, frameon=False, loc="lower right", labelcolor=INK, handlelength=2.2)
    axes[0].set_ylabel("Policy-alone success (%)", fontsize=7.5, color=INK)
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "fig_peg")


def fig_budgets(runs, logs, out):
    """Every seed of both methods against online steps (left) and total training hours (right)."""
    tasks = [t for t, keys in BUDGET_GROUPS.items() if all(any(r in logs for r in runs[runs["group"] == k]["run"]) for k in keys)]
    if not tasks:
        return
    fig, axes = plt.subplots(len(tasks), 2, figsize=(7.16, 1.95 * len(tasks) + 0.25), sharey=True, squeeze=False)
    for row, task in zip(axes, tasks):
        offline, last = 0.0, 0.0
        for key, color in zip(BUDGET_GROUPS[task], (BLUE, ORANGE)):
            for i, r in enumerate(runs[runs["group"] == key].itertuples()):
                if r.run not in logs:
                    continue
                x, y = policy_curve(logs[r.run])
                hours = hours_at(logs[r.run], x, r.offline_hours_est)
                offline, last = max(offline, r.offline_hours_est), max(last, hours[-1])
                for ax, xs in zip(row, (x, hours)):
                    ax.plot(xs, y, color=color, lw=1.2, ls=("-", "--", ":")[i % 3], label=GROUPS[key][0] if i == 0 else None)
        _curve_axes(row[0], 30000 if task == "cube" else 50000)
        _curve_axes(row[1], last)
        row[1].xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        row[1].set_xlabel("Training hours, offline included", fontsize=7.5, color=INK)
        shade = row[1].axvspan(0, offline, color=ORANGE, alpha=0.12, lw=0)
        name = {"cube": "Cube lift", "peg": "Peg insertion"}[task]
        row[0].set_title(f"{name}, by online steps", fontsize=8, color=INK, loc="left")
        row[1].set_title(f"{name}, by total training time", fontsize=8, color=INK, loc="left")
        row[0].set_ylabel("Policy-alone success (%)", fontsize=7.5, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles + [shade], labels + ["ConRFT's offline training"], fontsize=7, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.99), ncol=3, labelcolor=INK)
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "fig_budgets")


def fig_ablations(runs, out):
    """Final success of ConRFT without each of its parts; one dot per seed with its Wilson interval."""
    rows = [("cube", "cube_conrft", "Full HIL-ConRFT"), ("cube", "cube_from_sft", "no Cal-QL pretraining"),
            ("cube", "cube_conrft_scrambled", "no Octo pretraining"), ("cube", "cube_conrft_itv0", "no takeovers"), ("cube", "cube_hgdagger", "no RL (HG-DAgger)"),
            ("peg", "peg_conrft", "Full HIL-ConRFT"), ("peg", "peg_conrft_bc0", "no online BC"),
            ("peg", "peg_conrft_bc05", "online BC weight 0.5")]
    rows = [r for r in rows if (runs["group"] == r[1]).any()]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(3.5, 0.33 * len(rows) + 0.75))
    ticks, labels, pos, prev = [], [], 0.0, None
    for task, key, label in rows:
        if prev is not None and task != prev:
            pos += 0.6
        g = runs[runs["group"] == key]
        color = ORANGE if label.startswith("Full") else BLUE
        for off, r in zip(np.linspace(-0.22, 0.22, len(g)) if len(g) > 1 else [0.0], g.itertuples()):
            ax.plot([100 * r.ci_low, 100 * r.ci_high], [pos + off] * 2, color=color, lw=1.2, solid_capstyle="round")
            ax.plot(100 * r.success, pos + off, "o", color=color, ms=4.5, mec="white", mew=0.7)
        ticks.append(pos)
        labels.append(f"{task.capitalize()}: {label}")
        prev, pos = task, pos + 1
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_yticks(ticks, labels, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xlabel("Success over 100 test episodes (%), one dot per seed", fontsize=7.5, color=INK)
    _save(fig, out, "fig_ablations")


def fig_takeovers(runs, logs, out):
    """Hard peg task: learning curve of every seed, by when the simulated human helps."""
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    drawn = False
    for key, color, label in (("hard_none", BLUE, "no takeovers"), ("hard_random", AQUA, "at random times"),
                              ("hard_stuck", ORANGE, "when stuck")):
        for i, r in enumerate(runs[runs["group"] == key].itertuples()):
            if r.run in logs:
                x, y = policy_curve(logs[r.run])
                ax.plot(x, y, color=color, lw=1.3, ls=("-", "--", ":")[i % 3], label=f"{label}, seed {r.seed}")
                drawn = True
    if drawn:
        _curve_axes(ax, 50000)
        ax.set_ylabel("Policy-alone success (%)", fontsize=7.5, color=INK)
        ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, labelcolor=INK,
                  columnspacing=1.2, handlelength=2.2)
        _save(fig, out, "fig_takeovers")
    plt.close(fig)


def fig_robustness(table, out):
    """Success under each changed condition; small dots are seeds, the vertical bar is their mean."""
    tasks = [t for t in ROBUST if (table["task"] == t).any()]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 2.9), sharey=True, squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for (method, _), off, color in zip(ROBUST[task], (-0.17, 0.17), (BLUE, ORANGE)):
            for i, name in enumerate(PERTURBATIONS):
                y = 100 * table[(table["task"] == task) & (table["method"] == method) & (table["perturbation"] == name)]["success"]
                if len(y):
                    ax.plot([y.mean()] * 2, [i + off - 0.15, i + off + 0.15], color=color, lw=2.2, solid_capstyle="round")
                    ax.plot(y, [i + off] * len(y), "o", color=color, ms=4, mec="white", mew=0.6, label=method if i == 0 else None)
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_yticks(range(len(PERTURBATIONS)), PERTURBATIONS.values(), color=INK)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-2, 103)
        ax.set_xlabel("Success over 100 test episodes (%)", fontsize=7.5, color=INK)
        ax.set_title({"cube": "Cube lift", "peg": "Peg insertion"}[task], fontsize=8, color=INK, loc="left")
    axes[0][0].invert_yaxis()
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=2, labelcolor=INK)
    fig.tight_layout(w_pad=1.5)
    _save(fig, out, "fig_robustness")


def main(drive, out):
    os.makedirs(out, exist_ok=True)
    runs, logs = load(drive)
    groups, comparisons = group_table(runs), comparison_table(runs)
    runs.to_csv(f"{out}/runs.csv", index=False)
    groups.to_csv(f"{out}/groups.csv", index=False)
    comparisons.to_csv(f"{out}/comparisons.csv", index=False)
    write_tex(groups, f"{out}/groups.tex")
    fig_cube(runs, logs, out)
    fig_peg(runs, logs, out)
    budgets = budget_table(runs, logs)
    if len(budgets):
        budgets.to_csv(f"{out}/budgets.csv", index=False)
        fig_budgets(runs, logs, out)
    fig_ablations(runs, out)
    fig_takeovers(runs, logs, out)
    robustness = robustness_table(drive, runs)
    if len(robustness):
        robustness.to_csv(f"{out}/robustness.csv", index=False)
        fig_robustness(robustness, out)
    print(f"{len(runs)} runs analysed, results in {out}")
    return runs, groups, comparisons


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
