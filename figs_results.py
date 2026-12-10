"""Figures from the saved routing results: training curves (Fig. 5), scenarios (Fig. 7), ablation (Fig. 8)
and all agents vs planned/executed Dijkstra (Fig. 11).

Usage: python figs_results.py RESULTS_DIR SAC_DIR ALGOS_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figstyle import plt, C, SCEN, FULL_W, panel, save

RES, SAC, ALG, OUT = [Path(a) for a in sys.argv[1:5]]
OUT.mkdir(parents=True, exist_ok=True)
PLAN = {"Normal": 2.642, "Storm": 2.680, "Dense Traffic": 2.327, "Sparse Traffic": 3.221}
EXEC = {"Normal": 2.440, "Storm": 2.487, "Dense Traffic": 2.085, "Sparse Traffic": 3.159}
rng = np.random.default_rng(0)


def sd(s):
    return s.replace(" ", "_")


def ppo_seeds(s):
    r = json.load(open(RES / "experiments" / sd(s) / "raw_results.json"))
    return pd.DataFrame({"s": r["ppo_seed"], "c": r["ppo_path_costs"]}).groupby("s")["c"].mean().values


def file_seeds(files):
    return np.array([np.mean([e["path_cost"] for e in json.load(open(f))["episodes"]]) for f in files])


def sac_seeds(s):
    return file_seeds([SAC / sd(s) / f"seed{k}.json" for k in range(10)])


def algo_seeds(s, a):
    return file_seeds([ALG / sd(s) / f"{a}_seed{k}.json" for k in range(10)])


def boxes(ax, data, pos, colors, width=0.55):
    """Box (quartiles, whiskers 1.5 IQR, no fliers) with the individual seeds as points."""
    bp = ax.boxplot(data, positions=pos, widths=width, showfliers=False, patch_artist=True,
                    medianprops=dict(color="black", lw=1.0), whiskerprops=dict(color="#555", lw=0.6),
                    capprops=dict(color="#555", lw=0.6), boxprops=dict(lw=0.6, edgecolor="#555"))
    for b, c in zip(bp["boxes"], colors):
        b.set_facecolor(c); b.set_alpha(0.25)
    for p, x, c in zip(pos, data, colors):
        ax.scatter(p + rng.uniform(-0.13, 0.13, len(x)), x, s=7, color=c, zorder=3, lw=0)


def clip_note(ax, data, hi):
    n = sum(int((np.asarray(x) > hi).sum()) for x in data)
    if n:
        ax.text(0.99, 0.98, f"{n} seed{'s' if n > 1 else ''} above the axis", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color="#555")


# ---------------------------------------------------------------- Fig. 5: training curves
def fig_training():
    fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 1.9), sharey=True)
    for k, (ax, s) in enumerate(zip(axs, SCEN)):
        meds = []
        grid = np.linspace(0, 1.0, 200)
        for seed in range(10):
            m = pd.read_csv(RES / "experiments" / sd(s) / f"ppo_seed{seed}_monitor.monitor.csv", skiprows=1)
            steps = m["l"].cumsum().values / 1e6
            ret = m["r"].rolling(100, min_periods=10).mean().values
            ax.plot(steps, ret, color=C["ppo"], lw=0.4, alpha=0.35)
            meds.append(np.interp(grid, steps, ret, left=np.nan))
        ax.plot(grid, np.nanmedian(np.array(meds), axis=0), color="black", lw=1.0)
        ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_xlabel("Training steps (×10$^6$)")
        panel(ax, f"({'abcd'[k]}) {s}")
    axs[0].set_ylabel("Episode return\n(moving mean, 100 episodes)")
    h = [Line2D([], [], color=C["ppo"], lw=0.6, alpha=0.6, label="single seed"),
         Line2D([], [], color="black", lw=1.0, label="median of 10 seeds")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.2)
    save(fig, OUT / "Fig5_training_curves")


# ---------------------------------------------------------------- Fig. 7: PPO in the four scenarios
def fig_scenarios():
    d = [ppo_seeds(s) for s in SCEN]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.4))
    ax = axs[0]
    boxes(ax, d, range(1, 5), [C["ppo"]] * 4)
    for i, s in enumerate(SCEN, 1):
        ax.hlines(PLAN[s], i - 0.38, i + 0.38, color=C["plan"], ls="--", lw=0.9, zorder=4)
        ax.hlines(EXEC[s], i - 0.38, i + 0.38, color=C["exec"], ls=":", lw=1.3, zorder=4)
    hi = 3.75
    ax.set_ylim(1.95, hi); clip_note(ax, d, hi)
    ax.set_xticks(range(1, 5)); ax.set_xticklabels([s.replace(" ", "\n") for s in SCEN])
    ax.set_ylabel("Path-integrated cost per seed\n(cost·nm)")
    panel(ax, "(a) Path cost of the 10 PPO seeds")
    ax = axs[1]
    g = [100 * (x / PLAN[s] - 1) for x, s in zip(d, SCEN)]
    boxes(ax, g, range(1, 5), [C["ppo"]] * 4)
    ax.axhline(0, color=C["plan"], ls="--", lw=0.9)
    hi = 30
    ax.set_ylim(-2, hi); clip_note(ax, g, hi)
    ax.set_xticks(range(1, 5)); ax.set_xticklabels([s.replace(" ", "\n") for s in SCEN])
    ax.set_ylabel("Gap to the planned\nDijkstra route (%)")
    panel(ax, "(b) Gap to the planned Dijkstra route")
    h = [Line2D([], [], color=C["plan"], ls="--", lw=0.9, label="Dijkstra, planned"),
         Line2D([], [], color=C["exec"], ls=":", lw=1.3, label="Dijkstra, executed by the vessel model"),
         Line2D([], [], marker="o", ls="", color=C["ppo"], ms=3, label="PPO seed (mean of 30 episodes)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=2)
    save(fig, OUT / "Fig7_scenarios")


# ---------------------------------------------------------------- Fig. 8: ablation
def fig_ablation():
    a = json.load(open(RES / "ablation" / "ablation_raw.json"))
    names = list(a["variants"])
    d, arr = [], []
    for n in names:
        v = pd.DataFrame(a["variants"][n])
        d.append(v.groupby("seed")["path_costs_full_map"].mean().values)
        arr.append(100 * np.mean(v["arrived"]))
    labels = ["V1\nNo map", "V2\nTraffic map", "V3\nFull map", "V4\nFull map\n+ state"]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 2.3), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    boxes(ax, d, range(1, 5), [C["ppo"]] * 4)
    ax.axhline(a["baselines_full_map"]["Dijkstra"], color=C["plan"], ls="--", lw=0.9)
    hi = 4.2
    ax.set_ylim(2.4, hi); clip_note(ax, d, hi)
    ax.set_xticks(range(1, 5)); ax.set_xticklabels(labels)
    ax.set_ylabel("Path cost on the full map\nper seed (cost·nm)")
    panel(ax, "(a) Path-integrated cost")
    ax = axs[1]
    ax.bar(range(1, 5), arr, width=0.6, color=C["ppo"], alpha=0.8)
    for i, v in enumerate(arr, 1):
        ax.text(i, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, 110); ax.set_xticks(range(1, 5)); ax.set_xticklabels(labels)
    ax.set_ylabel("Arrival rate (%)")
    panel(ax, "(b) Arrival rate")
    h = [Line2D([], [], color=C["plan"], ls="--", lw=0.9, label="Dijkstra, planned (full map)"),
         Line2D([], [], marker="o", ls="", color=C["ppo"], ms=3, label="PPO seed (mean of 30 episodes)")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=2)
    save(fig, OUT / "Fig8_ablation")


# ---------------------------------------------------------------- Fig. 11: all agents
def fig_algos():
    names = ["PPO", "SAC-D", "DQN", "DDQN", "PPO-cont", "SAC-cont", "DDPG", "TD3"]
    cols = [C["ppo"], C["sac"], C["dqn"], C["dqn"]] + [C["cont"]] * 4
    fig, axs = plt.subplots(1, 4, figsize=(FULL_W, 2.3))
    for k, (ax, s) in enumerate(zip(axs, SCEN)):
        d = [ppo_seeds(s), sac_seeds(s)] + [algo_seeds(s, a) for a in
                                            ["DQN-1M", "DDQN-1M", "PPO-cont", "SAC-cont", "DDPG", "TD3"]]
        boxes(ax, d, range(1, 9), cols, width=0.6)
        ax.axhline(PLAN[s], color=C["plan"], ls="--", lw=0.9)
        ax.axhline(EXEC[s], color=C["exec"], ls=":", lw=1.3)
        lo = min(EXEC[s], min(x.min() for x in d)) - 0.05
        hi = np.percentile(np.concatenate(d), 97) + 0.08
        ax.set_ylim(lo, hi); clip_note(ax, d, hi)
        ax.set_xticks(range(1, 9)); ax.set_xticklabels(names, rotation=60, ha="right", rotation_mode="anchor")
        panel(ax, f"({'abcd'[k]}) {s}")
    axs[0].set_ylabel("Path cost per seed\n(cost·nm)")
    h = [Line2D([], [], color=C["plan"], ls="--", lw=0.9, label="Dijkstra, planned"),
         Line2D([], [], color=C["exec"], ls=":", lw=1.3, label="Dijkstra, executed"),
         Patch(facecolor=C["ppo"], alpha=0.5, label="PPO (discrete)"),
         Patch(facecolor=C["sac"], alpha=0.5, label="SAC-Discrete"),
         Patch(facecolor=C["dqn"], alpha=0.5, label="DQN / Double DQN"),
         Patch(facecolor=C["cont"], alpha=0.5, label="continuous actions")]
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.tight_layout(w_pad=0.8)
    save(fig, OUT / "Fig11_all_agents")


if __name__ == "__main__":
    fig_training(); fig_scenarios(); fig_ablation(); fig_algos()
    print("done:", OUT)
