"""
s510h.py -- Section 5.10 Protocol B static churn baseline at n_eps episodes/seed/departure (default 30),
paired with per_episode_B_30.csv from s510g.py evalB 30.

For every (departure, seed) the frozen controller and the fixed re-planner are run on the departure map
held FROZEN (TimeVaryingEnv mode "A"), with the same env seed (seed*1000) and the same n_eps resets as in
s510g.evalB, so episode e has the same start as in the time-varying run. On a frozen map re-planning has
nothing to gain: replan - frozen is the mechanism churn. NET = (time-varying diff) - (static diff),
paired per departure (means over 10 seeds x n_eps episodes).

Run (from the repository folder):
    python s510h.py staticB 30     # -> static_B_30.csv, within_voyage_30.md   (~1 h)
    python s510h.py summary        # recompute within_voyage_30.md from the two CSVs only
"""
import sys
import csv
import numpy as np
from scipy import stats

import s510e as tv
import s510f as f5                      # ReplanFixed
import s510g as g                       # _ctrl_ep
import planners_compare as pc

B_CSV = tv.OUT / "per_episode_B_30.csv"
S_CSV = tv.OUT / "static_B_30.csv"


def staticB(n_eps):
    provider, hours = tv.make_provider()
    deps = tv._june_departures(hours)
    print(f"[staticB] {len(deps)} departures x 10 seeds x {n_eps} eps, map FROZEN at departure", flush=True)
    with open(S_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["seed", "t_dep", "frozen_static", "replan_static"])
        for di, t_dep in enumerate(deps):
            for seed in range(10):
                sd = seed * 1000
                env_fr = tv.TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode="A", seed=sd)
                env_rp = tv.TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode="A", seed=sd)
                ctrl_fr = tv._Frozen(provider, t_dep, pc); ctrl_rp = f5.ReplanFixed(provider, t_dep, pc)
                frs, rps = [], []
                for _ in range(n_eps):
                    frs.append(g._ctrl_ep(env_fr, ctrl_fr, provider, t_dep)[0])
                    rps.append(g._ctrl_ep(env_rp, ctrl_rp, provider, t_dep)[0])
                w.writerow([seed, str(t_dep), round(float(np.mean(frs)), 6), round(float(np.mean(rps)), 6)])
            fh.flush()
            if (di + 1) % 10 == 0:
                print(f"  staticB {di + 1}/{len(deps)}", flush=True)
    summary()


def summary():
    tvc = {}
    for r in csv.DictReader(open(B_CSV, encoding="utf-8")):
        tvc.setdefault((r["t_dep"], int(r["seed"])), (float(r["frozen"]), float(r["replan"])))
    stc = {(r["t_dep"], int(r["seed"])): (float(r["frozen_static"]), float(r["replan_static"]))
           for r in csv.DictReader(open(S_CSV, encoding="utf-8"))}
    assert set(tvc) == set(stc), "time-varying and static CSVs cover different (departure, seed) cells"
    deps = sorted({k[0] for k in tvc}); seeds = sorted({k[1] for k in tvc})

    def dep_mean(src, i):        # per-departure mean over seeds
        return np.array([np.mean([src[(d, s)][i] for s in seeds]) for d in deps])

    ftv, rtv, fst, rst = dep_mean(tvc, 0), dep_mean(tvc, 1), dep_mean(stc, 0), dep_mean(stc, 1)
    rel_tv = 100 * (rtv - ftv) / ftv
    rel_st = 100 * (rst - fst) / fst
    rel_net = rel_tv - rel_st

    rng = np.random.default_rng(0)

    def line(name, rel):
        m = rng.choice(rel, (10000, len(rel)), replace=True).mean(axis=1)
        lo, hi = np.percentile(m, [2.5, 97.5])
        p = stats.wilcoxon(rel).pvalue if np.ptp(rel) > 0 else float("nan")
        return (f"{name}: mean {rel.mean():+.2f}% [95% CI {lo:+.2f}, {hi:+.2f}]  median {np.median(rel):+.2f}%  "
                f"Wilcoxon(n={len(rel)}) p={p:.2e}  (>0 on {(rel > 0).mean()*100:.0f}%)")

    per_seed = [100 * np.mean([(tvc[(d, s)][1] - tvc[(d, s)][0]) / tvc[(d, s)][0]
                               - (stc[(d, s)][1] - stc[(d, s)][0]) / stc[(d, s)][0] for d in deps]) for s in seeds]
    out = ["# Protocol B within-voyage, 30 episodes/seed, paired static baseline", "",
           f"departures: {len(deps)}  seeds: {len(seeds)}  (per-departure means over seeds x episodes)", "",
           f"frozen  time-varying  mean {ftv.mean():.4f}",
           f"replan  time-varying  mean {rtv.mean():.4f}",
           f"frozen  static        mean {fst.mean():.4f}",
           f"replan  static        mean {rst.mean():.4f}", "",
           line("within-voyage (replan-frozen, time-varying)", rel_tv),
           line("static churn baseline (replan-frozen, static; ideal 0)", rel_st),
           line("NET effect of the map changing (time-varying - static)", rel_net), "",
           "NET per seed (%): " + " ".join(f"{x:+.2f}" for x in per_seed), ""]
    (tv.OUT / "within_voyage_30.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out)); print(f"\n[staticB] wrote {tv.OUT / 'within_voyage_30.md'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "staticB"
    if mode == "staticB":
        staticB(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    elif mode == "summary":
        summary()
    else:
        raise SystemExit(f"unknown stage {mode!r}")
