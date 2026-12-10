"""
s510g.py -- Section 5.10 at n_eps episodes/seed/departure (default 30), paired references, fixed
re-planner. Each (departure, seed) uses one env per rollout, reset n_eps times, so episode e of the
agent, the frozen controller and the re-planner all share start e (MaritimeEnv(seed*1000)'s e-th draw):
agent and references are paired per episode. The static churn baseline is NOT recomputed here (it is
+0.37 %, established and start-distribution-stable); the within-voyage NET subtracts it.

Run (from the repository folder):
    python s510g.py evalA 30     # -> per_episode_A_30.csv, summary_A_30.md
    python s510g.py evalB 30     # -> per_episode_B_30.csv, within_voyage_30.md   (~3-5 h)
"""
import sys
import csv
import math
import numpy as np
from scipy import stats

import s510e as tv
import s510f as f5                      # ReplanFixed
import run_experiments as rx
import planners_compare as pc

STATIC_BASELINE_PCT = 0.37              # replan-frozen on a frozen map (mechanism churn), from check_static_replan


def _sail(env, wp, look_nm=3.0):
    """pc.follow's loop without the initial reset (env already at its drawn start)."""
    k, info = 0, {"arrived": False}
    for _ in range(rx.MAX_STEPS):
        here = (env.lat, env.lon)
        k = min(range(k, min(len(wp), k + 15)), key=lambda i: rx.haversine(*here, *wp[i]))
        if rx.haversine(*here, *wp[k]) < 0.6 and k < len(wp) - 1:
            k += 1
        tgt = wp[k]
        for i in range(k, len(wp)):
            if rx.haversine(*here, *wp[i]) > look_nm:
                break
            if pc.los(here, wp[i]):
                tgt = wp[i]
        want = rx.bearing(*here, *tgt)
        best = None
        for a, turn in ((0, 0.0), (1, -rx.TURN_DEG), (2, rx.TURN_DEG)):
            cog = (env.cog + turn) % 360
            d = env.sog * rx.DT_HOURS
            nl = env.lat + d * math.cos(math.radians(cog)) / 60.0
            no = env.lon + d * math.sin(math.radians(cog)) / (60.0 * math.cos(math.radians(env.lat)))
            err = abs((cog - want + 180) % 360 - 180) + (1000.0 if not pc.nav_at(nl, no) else 0.0)
            if best is None or err < best[1]:
                best = (a, err)
        _, _, term, trunc, info = env.step(best[0])
        if term or trunc:
            break
    return list(env.trajectory) + [rx.GOAL], int(info.get("arrived", False))


def _policy_ep(env, model, provider, t_dep):
    obs, _ = env.reset(); done = False; total = 0.0; info = {"arrived": 0}
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(a)); total += info["cost"]; done = term or trunc
    return tv._complete(env, provider, t_dep, total, info), int(info.get("arrived", 0))


def _ctrl_ep(env, ctrl, provider, t_dep):
    env.reset(); ctrl.reset(env); done = False; total = 0.0; info = {"arrived": 0}
    while not done:
        _, _, term, trunc, info = env.step(ctrl.act(env)); total += info["cost"]; done = term or trunc
    return tv._complete(env, provider, t_dep, total, info), int(info.get("arrived", 0))


# ------------------------------------------------------------------ Protocol A
def evalA(n_eps):
    provider, hours = tv.make_provider()
    deps = tv._june_departures(hours)
    static, dist = tv._load_models()
    s_ij = rx.latlon_to_ij(*rx.START); g_ij = rx.latlon_to_ij(*rx.GOAL)
    print(f"[evalA] {len(deps)} departures x 10 seeds x {n_eps} eps, paired executed", flush=True)
    ep = tv.OUT / "per_episode_A_30.csv"
    with open(ep, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["agent", "seed", "t_dep", "cost", "arrived", "planned", "executed"])
        for di, t_dep in enumerate(deps):
            M, F = provider(t_dep)
            poly = pc.ij_polyline(rx.dijkstra(M, s_ij, g_ij)); planned = rx.path_cost_nm(poly, M)[0]
            wp = tv._densify(poly)
            for seed in range(10):
                envf = rx.MaritimeEnv(M, seed=seed * 1000, fields=F)
                exs = []
                for _ in range(n_eps):
                    envf.reset(); exs.append(rx.path_cost_nm(_sail(envf, wp)[0], M)[0])
                executed = float(np.mean(exs))
                for model, tag in ((static[seed], "static"), (dist[seed], "dist")):
                    res = rx.evaluate_ppo(model, M, n_eps, seed, F)
                    cost = float(np.mean([r["path_cost"] for r in res]))
                    arr = float(np.mean([r["arrived"] for r in res]))
                    w.writerow([tag, seed, str(t_dep), round(cost, 6), round(arr, 4), round(planned, 6), round(executed, 6)])
            if (di + 1) % 20 == 0:
                print(f"  A {di + 1}/{len(deps)}", flush=True)
    _summary(ep, "A", ("planned", "executed"))


# ------------------------------------------------------------------ Protocol B
def evalB(n_eps):
    provider, hours = tv.make_provider()
    deps = tv._june_departures(hours)
    static, dist = tv._load_models()
    print(f"[evalB] {len(deps)} departures x 10 seeds x {n_eps} eps, fixed replan, paired", flush=True)
    ep = tv.OUT / "per_episode_B_30.csv"
    with open(ep, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["agent", "seed", "t_dep", "cost", "arrived", "frozen", "replan"])
        for di, t_dep in enumerate(deps):
            for seed in range(10):
                sd = seed * 1000
                env_fr = tv.TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode="B", seed=sd)
                env_rp = tv.TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode="B", seed=sd)
                ctrl_fr = tv._Frozen(provider, t_dep, pc); ctrl_rp = f5.ReplanFixed(provider, t_dep, pc)
                frs, rps = [], []
                for _ in range(n_eps):
                    frs.append(_ctrl_ep(env_fr, ctrl_fr, provider, t_dep)[0])
                    rps.append(_ctrl_ep(env_rp, ctrl_rp, provider, t_dep)[0])
                frozen, replan = float(np.mean(frs)), float(np.mean(rps))
                for model, tag in ((static[seed], "static"), (dist[seed], "dist")):
                    env_ag = tv.TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode="B", seed=sd)
                    cs, ars = [], []
                    for _ in range(n_eps):
                        c, a = _policy_ep(env_ag, model, provider, t_dep); cs.append(c); ars.append(a)
                    w.writerow([tag, seed, str(t_dep), round(float(np.mean(cs)), 6), round(float(np.mean(ars)), 4),
                                round(frozen, 6), round(replan, 6)])
            if (di + 1) % 10 == 0:
                print(f"  B {di + 1}/{len(deps)}", flush=True)
    _summary(ep, "B", ("frozen", "replan"))


# ------------------------------------------------------------------ summary (Table 9 + within-voyage)
def _summary(ep, proto, refs):
    rows = list(csv.DictReader(open(ep, encoding="utf-8")))
    for r in rows:
        r["seed"] = int(r["seed"]); r["cost"] = float(r["cost"]); r["arrived"] = float(r["arrived"])
        r[refs[0]] = float(r[refs[0]]); r[refs[1]] = float(r[refs[1]])
    deps = sorted({r["t_dep"] for r in rows})
    plan_by = {r["t_dep"]: r[refs[0]] for r in rows}
    stress = set(sorted(plan_by, key=plan_by.get)[-20:])

    def boot(a, n=5000):
        a = np.asarray(a); m = [np.mean(np.random.choice(a, len(a), replace=True)) for _ in range(n)]
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    def iqm(a):
        q = np.sort(np.asarray(a)); k = len(q) // 4; return q[k:len(q) - k].mean()

    out = [f"# Section 5.10 Protocol {proto} -- {len(deps)} departures x 10 seeds x n_eps (paired)", ""]
    for scope, sel in (("FULL", None), ("STRESS20", stress)):
        rs = [r for r in rows if sel is None or r["t_dep"] in sel]
        r0 = float(np.mean([r[refs[0]] for r in rs])); r1 = float(np.mean([r[refs[1]] for r in rs]))
        out += [f"## {scope}  ({refs[0]} {r0:.3f}, {refs[1]} {r1:.3f})", ""]
        for tag in ("dist", "static"):
            sm = np.array([np.mean([r["cost"] for r in rs if r["agent"] == tag and r["seed"] == s]) for s in range(10)])
            arr = 100 * np.mean([r["arrived"] for r in rs if r["agent"] == tag])
            lo, hi = boot(sm)
            out.append(f"- PPO-{tag}: mean {sm.mean():.3f} CI[{lo:.3f},{hi:.3f}] SD {sm.std(ddof=1):.3f} "
                       f"med {np.median(sm):.3f} IQM {iqm(sm):.3f} arr {arr:.1f}%  "
                       f"vs {refs[0]} {100*(np.median(sm)/r0-1):+.1f}%  vs {refs[1]} {100*(np.median(sm)/r1-1):+.1f}%")
        out.append("")
    if proto == "B":
        per = {}
        for r in rows:
            per.setdefault(r["t_dep"], (r["frozen"], r["replan"]))
        fr = np.array([v[0] for v in per.values()]); rp = np.array([v[1] for v in per.values()])
        diff = rp - fr; rel = 100 * diff / fr
        p = stats.wilcoxon(diff).pvalue if np.ptp(diff) > 0 else float("nan")
        net = rel.mean() - STATIC_BASELINE_PCT
        out += ["## Within-voyage (replan - frozen, time-varying), 120 departures",
                f"- mean {diff.mean():+.4f} ({rel.mean():+.2f}%)  median {np.median(diff):+.4f}  Wilcoxon p={p:.2e}",
                f"- static churn baseline {STATIC_BASELINE_PCT:+.2f}% (established); NET of map change {net:+.2f}%", ""]
    (tv.OUT / f"summary_{proto}_30.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out)); print(f"\n[eval{proto}] wrote {ep} and summary_{proto}_30.md")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "evalA"
    n_eps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    if mode == "evalA":
        evalA(n_eps)
    elif mode == "evalB":
        evalB(n_eps)
    else:
        raise SystemExit(f"unknown stage {mode!r}")
