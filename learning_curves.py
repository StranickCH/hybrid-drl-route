"""Learning curves and sample efficiency of the DRL algorithms (Section 5.9 of the paper), from the logs already saved.

No training. The checkpoint-selection evaluations (5 deterministic episodes on fixed start positions
every EVAL_EVERY environment steps) of every seed: PPO (results\\experiments), SAC-Discrete
(sac_results), A2C, DQN, DDPG, TD3, PPO-cont, SAC-cont (results\\algos_compare).
Per seed: the evaluation return over the environment steps; steps to reach 90% of the seed's own
improvement (from its first evaluation to its best); training time where it was recorded.

  python learning_curves.py        # a few seconds
Output: results\\learning_curves\\ (curves.csv, summary.md, fig_learning_curves.png)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as rx     # noqa: E402

OUT = Path(rx.RESULTS_DIR) / "learning_curves"
ALGOS = ["PPO", "SAC-Discrete", "A2C", "DQN", "DQN-1M", "DDQN-1M", "DDPG", "TD3", "PPO-cont", "SAC-cont"]


def curves():
    rows = []
    for scen in rx.SCENARIOS:
        sd = scen.replace(" ", "_")
        for s in range(rx.N_SEEDS):
            f = Path(rx.EXP_DIR) / sd / f"ppo_seed{s}_best" / "evaluations.npz"
            if f.exists():
                z = np.load(f)
                rows += [{"scenario": scen, "algo": "PPO", "seed": s, "step": int(t), "ret": float(r.mean())}
                         for t, r in zip(z["timesteps"], z["results"])]
            f = Path(rx.ROOT) / "sac_results" / sd / f"seed{s}.json"
            if f.exists():
                rows += [{"scenario": scen, "algo": "SAC-Discrete", "seed": s, "step": c["step"], "ret": c["eval_return"]}
                         for c in json.load(open(f))["curve"]]
            for a in ALGOS[2:]:
                f = Path(rx.RESULTS_DIR) / "algos_compare" / sd / f"{a}_seed{s}_best" / "evaluations.npz"
                if f.exists():
                    z = np.load(f)
                    rows += [{"scenario": scen, "algo": a, "seed": s, "step": int(t), "ret": float(r.mean())}
                             for t, r in zip(z["timesteps"], z["results"])]
    return pd.DataFrame(rows)


def train_minutes():
    rows = []
    for f in (Path(rx.RESULTS_DIR) / "algos_compare").glob("*/*_seed*.json"):
        d = json.load(open(f))
        rows.append({"scenario": d["scenario"], "algo": d["algo"], "seed": d["seed"], "train_min": d.get("train_min", np.nan)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    C = curves(); C.to_csv(OUT / "curves.csv", index=False)
    rows = []
    for (scen, a, s), d in C.groupby(["scenario", "algo", "seed"]):
        d = d.sort_values("step")
        r0, rb = d.ret.iloc[0], d.ret.max()
        thr = r0 + 0.9 * (rb - r0)
        rows.append({"scenario": scen, "algo": a, "seed": s, "best_return": rb, "final_return": d.ret.iloc[-1],
                     "steps_to_90pct": int(d.step[d.ret >= thr].iloc[0]) if rb > r0 else int(d.step.iloc[0]),
                     "best_at_step": int(d.loc[d.ret.idxmax(), "step"]),
                     "total_steps": int(d.step.max())})
    S = pd.DataFrame(rows)
    T = train_minutes()
    L = ["# Learning curves of the DRL algorithms (checkpoint-selection evaluations, environment v3)", "",
         "Medians over seeds. Return = mean over the 5 deterministic evaluation episodes (reward of the main "
         "experiment). Steps to 90% = first evaluation reaching 90% of the seed's improvement from its first "
         "evaluation to its best.", ""]
    for scen, d in S.groupby("scenario", sort=False):
        g = d.groupby("algo").agg(seeds=("seed", "size"), best_return=("best_return", "median"),
                                  final_return=("final_return", "median"), steps_to_90pct=("steps_to_90pct", "median"),
                                  best_at_step=("best_at_step", "median"), total_steps=("total_steps", "max"))
        if len(T):
            g = g.join(T[T.scenario == scen].groupby("algo").train_min.median().rename("train min / seed"))
        L += [f"## {scen}", "", "```", g.reindex([a for a in ALGOS if a in g.index]).round(1).to_string(), "```", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    figure(C)
    print(f"summary: {OUT / 'summary.md'}")


def figure(C):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scens = list(C.scenario.unique())
    fig, axs = plt.subplots(1, len(scens), figsize=(4.5 * len(scens), 3.8), squeeze=False)
    for ax, scen in zip(axs[0], scens):
        for a in ALGOS:
            d = C[(C.scenario == scen) & (C.algo == a)]
            if not len(d):
                continue
            p = d.pivot_table(index="step", columns="seed", values="ret")
            med = p.median(1)
            ax.plot(med.index, med.values, label=a, lw=1.2)
            ax.fill_between(med.index, p.quantile(0.25, 1), p.quantile(0.75, 1), alpha=0.15)
        ax.set_xscale("log"); ax.set_title(scen, fontsize=9); ax.set_xlabel("environment steps")
        ax.set_ylim(bottom=max(C[C.scenario == scen].ret.quantile(0.05), -2000))
    axs[0][0].set_ylabel("evaluation return (median, IQR)"); axs[0][0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_learning_curves.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
