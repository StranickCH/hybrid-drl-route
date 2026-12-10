"""
fig12e.py -- Figure 12 of Section 5.10, drawn from the re-check results (land = 1.0 in the metric,
re-planner on the hour change), as asked in the experiment specification:

  (a) seed box plots of PPO-dist and PPO-static in protocols A and B, with the Dijkstra references:
      planned (dashed) and executed (dotted) in A, frozen (dashed) and replan (dotted) in B;
  (b) cost against departure time in June (protocol B): Dijkstra-replan and the median seed of
      PPO-dist and of PPO-static;
  (c) routes on the most expensive departure (protocol B): PPO-static, PPO-dist, Dijkstra-frozen
      and Dijkstra-replan, from the same start (the first episode start of the PPO-dist median seed).

Panels (a) and (b) are read from the CSV files only; panel (c) rolls out the stored models, so it
needs the ERA5 files and the models (skip it with --no-routes).

Run from the folder that holds run_experiments.py and s510e.py:
    python fig12e.py                       # -> results/section510/recheck/fig12.png / .pdf
    python fig12e.py --no-routes           # panels (a) and (b) only
    python fig12e.py --dir results/section510   # draw from the 30.11 run instead
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 9,
                     "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5})

HERE = Path(__file__).resolve().parent
C_DIST, C_STAT, C_REF = "#1f77b4", "#2ca02c", "black"


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        r["seed"] = int(r["seed"])
        for k in r:
            if k not in ("agent", "seed", "t_dep"):
                r[k] = float(r[k])
    return rows


def seed_means(rows, tag, key="cost"):
    return np.array([np.mean([r[key] for r in rows if r["agent"] == tag and r["seed"] == s]) for s in range(10)])


def median_seed(rows, tag):
    sm = seed_means(rows, tag)
    return int(np.argsort(sm)[len(sm) // 2])


def panel_box(ax, ins, A, B):
    data = [seed_means(A, "dist"), seed_means(A, "static"), seed_means(B, "dist"), seed_means(B, "static")]
    pos = [1, 2, 3.6, 4.6]
    bp = ax.boxplot(data, positions=pos, widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(marker="o", markersize=3.5, markerfacecolor="none"))
    for patch, c in zip(bp["boxes"], [C_DIST, C_STAT, C_DIST, C_STAT]):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    for med in bp["medians"]:
        med.set_color("black")
    refs = [(A, 0.55, 2.45, "planned", "executed"), (B, 3.15, 5.05, "frozen", "replan")]
    for rows, x0, x1, k_dash, k_dot in refs:
        ax.hlines(seed_means(rows, "dist", k_dash).mean(), x0, x1, color=C_REF, ls="--", lw=0.9)
        ax.hlines(seed_means(rows, "dist", k_dot).mean(), x0, x1, color=C_REF, ls=":", lw=1.2)
    ax.set_yscale("log")
    ax.set_xticks(pos)
    ax.set_xticklabels(["dist\n(A)", "static\n(A)", "dist\n(B)", "static\n(B)"])
    ax.set_xlim(0.4, 5.2)
    ax.set_ylabel("seed-mean cost (cost·nm, log scale)")
    ax.plot([], [], color=C_REF, ls="--", lw=0.9, label="Dijkstra planned (A) / frozen (B)")
    ax.plot([], [], color=C_REF, ls=":", lw=1.2, label="Dijkstra executed (A) / replan (B)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), framealpha=0.9)
    # zoom on PPO-dist: the references and the PPO-dist boxes are within a few per cent
    bi = ins.boxplot([data[0], data[2]], positions=[1, 2], widths=0.5, patch_artist=True,
                     flierprops=dict(marker="o", markersize=3, markerfacecolor="none"))
    for patch in bi["boxes"]:
        patch.set_facecolor(C_DIST); patch.set_alpha(0.5)
    for med in bi["medians"]:
        med.set_color("black")
    for xc, (rows, _, _, k_dash, k_dot) in zip((1, 2), refs):
        ins.hlines(seed_means(rows, "dist", k_dash).mean(), xc - 0.4, xc + 0.4, color=C_REF, ls="--", lw=0.9)
        ins.hlines(seed_means(rows, "dist", k_dot).mean(), xc - 0.4, xc + 0.4, color=C_REF, ls=":", lw=1.2)
    ins.set_xticks([1, 2]); ins.set_xticklabels(["A", "B"])
    ins.set_xlim(0.4, 2.6)
    ins.set_ylabel("seed-mean cost (cost·nm)")
    ins.set_title("PPO-dist, linear scale", pad=3)
    ax.set_title("(a) seed means, protocols A and B (right: PPO-dist enlarged)", y=-0.24, x=0.8)


def panel_time(ax, B):
    deps = sorted({r["t_dep"] for r in B})
    x = np.array([np.datetime64(d) for d in deps]).astype("datetime64[m]").astype(object)
    rep = [np.mean([r["replan"] for r in B if r["t_dep"] == d and r["agent"] == "dist"]) for d in deps]
    ax.plot(x, rep, color=C_REF, lw=1.3, label="Dijkstra-replan (mean of the 10 seed-starts)")
    for tag, c, name in (("dist", C_DIST, "PPO-dist"), ("static", C_STAT, "PPO-static")):
        s = median_seed(B, tag)
        y = [next(r["cost"] for r in B if r["t_dep"] == d and r["agent"] == tag and r["seed"] == s) for d in deps]
        ax.plot(x, y, color=c, lw=1.0, label=f"{name} (median seed {s})")
    ax.set_yscale("log")
    ax.set_ylabel("cost (cost·nm, log scale)")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlim(x[0], x[-1])
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_title("(b) cost against departure time, protocol B (June 2024)", y=-0.3)


def panel_routes(ax, A, B):
    import s510i as I                      # land = 1.0 and the hourly re-planner, as in the re-check
    I.use_land_cost()
    I.use_replan_on_hour()
    import s510e as tv
    import s510f as f5
    import run_experiments as rx
    import planners_compare as pc
    from stable_baselines3 import PPO

    planned = {r["t_dep"]: r["planned"] for r in A}
    t_worst = max(planned, key=planned.get)
    t_dep = np.datetime64(t_worst, "h")
    provider, _ = tv.make_provider()
    M, _ = provider(t_dep)
    s_dist, s_stat = median_seed(B, "dist"), median_seed(B, "static")
    start_seed = s_dist * 1000

    def env():
        return tv.TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode="B", seed=start_seed)

    def roll_policy(model):
        e = env(); obs, _ = e.reset(); done, info = False, {"arrived": 0}
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, te, tr, info = e.step(int(a)); done = te or tr
        return np.array(list(e.trajectory)), int(info.get("arrived", 0))

    def roll_ctrl(ctrl):
        e = env(); e.reset(); ctrl.reset(e); done, info = False, {"arrived": 0}
        while not done:
            _, _, te, tr, info = e.step(ctrl.act(e)); done = te or tr
        return np.array(list(e.trajectory)), int(info.get("arrived", 0))

    routes = [
        ("Dijkstra-frozen", roll_ctrl(tv._Frozen(provider, t_dep, pc)), "black", "-", 1.6),
        ("Dijkstra-replan", roll_ctrl(f5.ReplanFixed(provider, t_dep, pc)), "#d62728", "--", 1.4),
        (f"PPO-dist (seed {s_dist})", roll_policy(PPO.load(str(tv.MODELS / f"ppo_dist_seed{s_dist}.zip"), device="cpu")), C_DIST, "-", 1.4),
        (f"PPO-static (seed {s_stat})", roll_policy(PPO.load(str(tv.MODELS / f"ppo_static_seed{s_stat}.zip"), device="cpu")), C_STAT, "-", 1.4),
    ]
    ax.set_facecolor("#dfe6e9")
    pm = ax.pcolormesh(tv.PLON, tv.PLAT, np.ma.array(M, mask=~tv.NAV), shading="auto", cmap="YlOrRd")
    plt.colorbar(pm, ax=ax, fraction=0.046, pad=0.03, label="cost at departure")
    for name, (tr, arr), c, ls, lw in routes:
        ax.plot(tr[:, 1], tr[:, 0], color=c, ls=ls, lw=lw, label=name + ("" if arr else ", no arrival"))
    ax.plot(rx.START[1], rx.START[0], "o", color="white", mec="black", ms=6, zorder=5)
    ax.plot(rx.GOAL[1], rx.GOAL[0], "*", color="white", mec="black", ms=11, zorder=5)
    ax.set_xlim(-95.45, -94.6); ax.set_ylim(29.15, 29.85)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_title(f"(c) routes on the most expensive departure ({t_worst}), protocol B", y=-0.2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/section510/recheck")
    p.add_argument("--no-routes", action="store_true")
    args = p.parse_args()
    d = (HERE / args.dir) if not Path(args.dir).is_absolute() else Path(args.dir)
    A, B = load(d / "per_episode_A_30.csv"), load(d / "per_episode_B_30.csv")

    fig = plt.figure(figsize=(12, 8.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.25, 1], width_ratios=[1, 1.15], hspace=0.42, wspace=0.22)
    ga = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], width_ratios=[1.7, 1], wspace=0.38)
    panel_box(fig.add_subplot(ga[0]), fig.add_subplot(ga[1]), A, B)
    if not args.no_routes:
        axc = fig.add_subplot(gs[0, 1])
        try:
            panel_routes(axc, A, B)
        except Exception as exc:              # keep panels (a) and (b) even if the rollout fails
            import traceback; traceback.print_exc()
            axc.text(0.5, 0.5, f"panel (c) failed:\n{exc}", ha="center", va="center", transform=axc.transAxes)
    panel_time(fig.add_subplot(gs[1, :]), B)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"fig12.{ext}", dpi=300, bbox_inches="tight")
    print(f"[fig12] wrote {d / 'fig12.png'} and .pdf")


if __name__ == "__main__":
    main()
