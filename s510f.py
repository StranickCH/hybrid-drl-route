"""
s510f.py -- Section 5.10 re-evaluation fixing two reviewer blockers (imports the validated s510e):

  Problem A (paired references): the Dijkstra executed/frozen/replan references were a SINGLE follower
    start (seed 7), while agents are averaged over their seed-starts. Here each reference is computed on
    the SAME start as each agent seed -- pc.follow(..., seed=s*1000) and controllers with env seed s*1000
    reproduce MaritimeEnv(seed=s*1000)'s start, i.e. agent seed s's episode start -- so every
    "vs executed/frozen/replan" gap is paired over the agents' 10 seed-starts.

  Problem B (fixed re-planner): s510e._Replan used ij_to_latlon(i, j) (half-cell offset) which made it
    differ from _Frozen even on a static map (+2.56% artifact). ReplanFixed uses ij_to_latlon(i+0.5, j+0.5)
    anchored at the vessel's current position, matching _Frozen. The static-map churn is reported as a
    baseline and the NET within-voyage effect = (time-varying diff) - (static diff).

Run (from the repository folder):
    python s510f.py evalA     # -> per_episode_A_paired.csv, summary_A_paired.md
    python s510f.py evalB     # -> per_episode_B_paired.csv, within_voyage_fixed.md
"""
import sys
import csv
import numpy as np
from scipy import stats

import s510e as tv
import run_experiments as rx
import planners_compare as pc


class ReplanFixed:
    """Re-plan from the current cell; cell-centre convention (i+0.5, j+0.5) like _Frozen, anchored at
    the vessel's current position (not START, not half-cell-offset corners)."""
    def __init__(self, provider, t_dep, pc):
        self.pc = pc
    def reset(self, env):
        self.wp, self.k, self.last_hour = None, 0, None
    def act(self, env):
        hour = int(round(env.step_n * rx.DT_HOURS))
        if self.wp is None or hour != self.last_hour:
            self.last_hour = hour
            path = rx.dijkstra(env.cost_map, rx.latlon_to_ij(env.lat, env.lon), rx.latlon_to_ij(*rx.GOAL))
            here = (env.lat, env.lon)
            pts = [rx.ij_to_latlon(i + 0.5, j + 0.5) for (i, j) in path[1:-1]] if path else []
            self.wp = tv._densify([here] + pts + [rx.GOAL]); self.k = 0
        a, self.k = tv._follow_action(env, self.wp, self.k, self.pc)
        return a


def _run_ctrl(controller, provider, t_dep, seed, mode):
    env = tv.TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode=mode, seed=seed)
    env.reset(); controller.reset(env); done = False; total = 0.0; info = {"arrived": 0}
    while not done:
        _, _, term, trunc, info = env.step(controller.act(env)); total += info["cost"]; done = term or trunc
    return tv._complete(env, provider, t_dep, total, info), int(info.get("arrived", 0))


# ------------------------------------------------------------------ Protocol A
def evalA():
    provider, hours = tv.make_provider()
    deps = tv._june_departures(hours)
    static, dist = tv._load_models()
    s_ij = rx.latlon_to_ij(*rx.START); g_ij = rx.latlon_to_ij(*rx.GOAL)
    print(f"[evalA] {len(deps)} departures, executed paired to each agent seed-start", flush=True)
    ep = tv.OUT / "per_episode_A_paired.csv"
    with open(ep, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["agent", "seed", "t_dep", "cost", "arrived", "planned", "executed"])
        for di, t_dep in enumerate(deps):
            M, F = provider(t_dep)
            poly = pc.ij_polyline(rx.dijkstra(M, s_ij, g_ij))
            planned = rx.path_cost_nm(poly, M)[0]
            for seed in range(10):
                tr, _ = pc.follow(poly, M, F, seed=seed * 1000)        # SAME start as agent seed
                executed = rx.path_cost_nm(tr, M)[0]
                for model, tag in ((static[seed], "static"), (dist[seed], "dist")):
                    r = rx.evaluate_ppo(model, M, 1, seed, F)[0]
                    w.writerow([tag, seed, str(t_dep), round(r["path_cost"], 6), int(r["arrived"]),
                                round(planned, 6), round(executed, 6)])
            if (di + 1) % 20 == 0:
                print(f"  A {di + 1}/{len(deps)}", flush=True)
    _summary_A(ep)


def _summary_A(ep):
    rows = list(csv.DictReader(open(ep, encoding="utf-8")))
    for r in rows:
        r["seed"] = int(r["seed"]); r["cost"] = float(r["cost"]); r["arrived"] = int(r["arrived"])
        r["planned"] = float(r["planned"]); r["executed"] = float(r["executed"])
    planned = np.mean([r["planned"] for r in rows])
    exec_sm = np.array([np.mean([r["executed"] for r in rows if r["agent"] == "dist" and r["seed"] == s])
                        for s in range(10)])
    executed = exec_sm.mean()

    def seed_mean(tag):
        return np.array([np.mean([r["cost"] for r in rows if r["agent"] == tag and r["seed"] == s]) for s in range(10)])

    out = ["# Protocol A -- paired executed (reviewer Problem A)", "",
           f"- departures: {len({r['t_dep'] for r in rows})}  seeds: 10  starts/departure: 10 (one per seed, agent<->reference matched)",
           f"- Dijkstra planned {planned:.4f}   executed (mean over the 10 seed-starts) {executed:.4f}", ""]
    for tag in ("dist", "static"):
        sm = seed_mean(tag); a = 100 * np.mean([r["arrived"] for r in rows if r["agent"] == tag])
        gp = 100 * (np.median(sm) / planned - 1); ge = 100 * (np.median(sm) / executed - 1)
        wp = stats.wilcoxon(sm - planned).pvalue if np.ptp(sm - planned) > 0 else float("nan")
        we = stats.wilcoxon(sm - exec_sm).pvalue if np.ptp(sm - exec_sm) > 0 else float("nan")
        out += [f"## PPO-{tag}",
                f"- seed-mean cost: median {np.median(sm):.4f}  mean {sm.mean():.4f}  SD {sm.std(ddof=1):.4f}  arrival {a:.1f}%",
                f"- gap vs planned:  median {gp:+.1f}%  (Wilcoxon over 10 seeds p={wp:.3f})",
                f"- gap vs executed (paired per seed): median {ge:+.1f}%  (Wilcoxon p={we:.3f})", ""]
    mw = stats.mannwhitneyu(seed_mean("static"), seed_mean("dist")).pvalue
    out += [f"## PPO-static vs PPO-dist: Mann-Whitney p={mw:.4f}", ""]
    (tv.OUT / "summary_A_paired.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out)); print(f"\n[evalA] wrote {ep} and summary_A_paired.md")


# ------------------------------------------------------------------ Protocol B
def evalB():
    provider, hours = tv.make_provider()
    deps = tv._june_departures(hours)
    static, dist = tv._load_models()
    print(f"[evalB] {len(deps)} departures, fixed re-planner, paired, + static baseline", flush=True)
    ep = tv.OUT / "per_episode_B_paired.csv"
    wv = []  # per departure: (frozen_tv, replan_tv, frozen_static, replan_static), each mean over 10 seed-starts
    with open(ep, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["agent", "seed", "t_dep", "cost", "arrived", "frozen", "replan"])
        for di, t_dep in enumerate(deps):
            ftv, rtv, fst, rst = [], [], [], []
            for seed in range(10):
                sd = seed * 1000
                cf_tv, _ = _run_ctrl(tv._Frozen(provider, t_dep, pc), provider, t_dep, sd, "B")
                cr_tv, _ = _run_ctrl(ReplanFixed(provider, t_dep, pc), provider, t_dep, sd, "B")
                cf_st, _ = _run_ctrl(tv._Frozen(provider, t_dep, pc), provider, t_dep, sd, "A")
                cr_st, _ = _run_ctrl(ReplanFixed(provider, t_dep, pc), provider, t_dep, sd, "A")
                ftv.append(cf_tv); rtv.append(cr_tv); fst.append(cf_st); rst.append(cr_st)
                for model, tag in ((static[seed], "static"), (dist[seed], "dist")):
                    c, a = tv._run_policy_B(model, provider, t_dep, seed)
                    w.writerow([tag, seed, str(t_dep), round(c, 6), a, round(cf_tv, 6), round(cr_tv, 6)])
            wv.append((np.mean(ftv), np.mean(rtv), np.mean(fst), np.mean(rst)))
            if (di + 1) % 20 == 0:
                print(f"  B {di + 1}/{len(deps)}", flush=True)
    _summary_B(ep, np.array(wv))


def _summary_B(ep, wv):
    ftv, rtv, fst, rst = wv[:, 0], wv[:, 1], wv[:, 2], wv[:, 3]
    tv_diff, st_diff = rtv - ftv, rst - fst
    net = tv_diff - st_diff

    def line(name, d, base):
        rel = 100 * d / base
        p = stats.wilcoxon(d).pvalue if np.ptp(d) > 0 else float("nan")
        return (f"{name}: mean {d.mean():+.4f} ({rel.mean():+.2f}%)  median {np.median(d):+.4f}  "
                f"Wilcoxon(n={len(d)}) p={p:.2e}  (>0 on {(d > 0).mean()*100:.0f}%)")

    out = ["# Protocol B -- fixed re-planner, paired, with static baseline (reviewer Problem B)", "",
           f"departures: {len(ftv)}  (per-departure means over 10 seed-starts)", "",
           f"frozen  time-varying  mean {ftv.mean():.4f}",
           f"replan  time-varying  mean {rtv.mean():.4f}   (fixed mechanism)",
           f"frozen  static        mean {fst.mean():.4f}",
           f"replan  static        mean {rst.mean():.4f}", "",
           line("within-voyage (replan-frozen, time-varying)", tv_diff, ftv),
           line("static churn baseline (replan-frozen, static; ideal 0)", st_diff, fst),
           line("NET effect of the map changing (time-varying - static)", net, ftv), "",
           "Interpretation: the static baseline is the irreducible re-planning churn (no map change, no",
           "possible benefit). The NET line is the honest within-voyage effect with the mechanism removed.",
           ]
    (tv.OUT / "within_voyage_fixed.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out)); print(f"\n[evalB] wrote {ep} and within_voyage_fixed.md")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "evalA"
    if mode == "evalA":
        evalA()
    elif mode == "evalB":
        evalB()
    else:
        raise SystemExit(f"unknown stage {mode!r}")
