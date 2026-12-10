"""
s510i.py -- Section 5.10 night re-check (reviewer items). Nothing existing is overwritten:
every output goes to results/section510/recheck/. Trained models are NOT retrained (except the
one reproducibility seed, saved separately).

Stages (each can be run alone; "all" runs them, three jobs in parallel):
  repro    retrain PPO-dist seed 0 with the original code into recheck/models_repro/ and compare it
           with the stored model (bit-identical weights?) and on 10 June departures x 30 episodes.
  control  PPO-static on its own Jan-Mar mean map, 10 seeds x 30 episodes, vs Dijkstra planned and
           executed (paired starts) -- once with the original scoring, once with land = 1.0.
  evalA    Protocol A at 30 episodes with the paper's metric: non-navigable cells cost 1.0
           (run_experiments.build_cost_map). Agent behaviour cannot change (the observation marks
           land as -1 and land moves are blocked), so only the scoring of route segments that touch
           land -- mainly the straight completion of unfinished routes -- changes.
  chainB   Protocol B at 30 episodes (land = 1.0) with the re-planner fixed to re-plan on the hour
           the map changes (int, not round) on the map valid for that hour, then the static churn
           baseline (map frozen) with the same re-planner.
  compare  sanity checks (arrival must be identical to the original run in A) + old vs new numbers,
           then table9_30.py on the recheck folder.

Run from the repository folder:
    python s510i.py all            # ~5-6 h on the i9 (3 jobs in parallel), then compare
    python s510i.py control        # ~10 min, single stage
"""
import csv
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s510e as tv                      # noqa: E402
import run_experiments as rx            # noqa: E402

ORIG = tv.OUT                           # results/section510 (original run, read only)
RE = ORIG / "recheck"
RE.mkdir(exist_ok=True)
N_EPS = 30


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- patches (applied per process)
def use_land_cost():
    """Paper metric: non-navigable cells cost 1.0, set after smoothing as in build_cost_map.
    Redirects tv.OUT to recheck/ so no original file is touched."""
    orig_compose = tv._compose

    def compose_land(ws, hs, sog, const):
        c = orig_compose(ws, hs, sog, const).copy()
        c[~tv.NAV] = 1.0
        return c

    tv._compose = compose_land
    shutil.copy2(ORIG / "scaling_constants.json", RE / "scaling_constants.json")
    d = np.load(ORIG / "jan_mar_mean.npz")
    cost = d["cost"].copy()
    cost[~tv.NAV] = 1.0
    np.savez(RE / "jan_mar_mean.npz", cost=cost, fields=d["fields"])
    tv.OUT = RE
    log("scoring: land = 1.0 (paper metric); outputs -> recheck/")


def use_replan_on_hour():
    """Re-plan when the simulated hour changes (int, as TimeVaryingEnv swaps the map) and on the
    map valid for that hour. In mode A (frozen map) the departure map is used, as before."""
    import s510f as f5

    class ReplanOnHour(f5.ReplanFixed):
        def __init__(self, provider, t_dep, pc):
            super().__init__(provider, t_dep, pc)
            self.provider = provider
            self.t_dep = np.datetime64(t_dep, "h")

        def act(self, env):
            hour = int(env.step_n * rx.DT_HOURS)
            if self.wp is None or hour != self.last_hour:
                self.last_hour = hour
                if getattr(env, "mode", "A") == "B":
                    cost, _ = self.provider(self.t_dep + np.timedelta64(hour, "h"))
                else:
                    cost = env.cost_map
                path = rx.dijkstra(cost, rx.latlon_to_ij(env.lat, env.lon), rx.latlon_to_ij(*rx.GOAL))
                here = (env.lat, env.lon)
                pts = [rx.ij_to_latlon(i + 0.5, j + 0.5) for (i, j) in path[1:-1]] if path else []
                self.wp = tv._densify([here] + pts + [rx.GOAL])
                self.k = 0
            a, self.k = tv._follow_action(env, self.wp, self.k, self.pc)
            return a

    f5.ReplanFixed = ReplanOnHour       # s510g / s510h look the class up at call time
    log("re-planner: on the hour (int), map of that hour")


# ---------------------------------------------------------------- stages
def stage_repro():
    from stable_baselines3 import PPO
    import torch
    provider, _ = tv.make_provider()                       # ORIGINAL provider, as in training
    hours = tv._hours_in(tv.DIST_WIN)
    out = RE / "models_repro"
    out.mkdir(exist_ok=True)
    sp = out / "ppo_dist_seed0"
    log("repro: retraining PPO-dist seed 0 (original code, CPU) ...")
    tv._train(lambda sd: tv.TimeVaryingEnv(provider, hours, mode="dist", seed=sd), 0, sp)

    a = PPO.load(str(tv.MODELS / "ppo_dist_seed0.zip"), device="cpu")
    b = PPO.load(str(sp.with_suffix(".zip")), device="cpu")
    sa, sb = a.policy.state_dict(), b.policy.state_dict()
    identical = all(torch.equal(sa[k], sb[k]) for k in sa)
    maxdiff = max(float((sa[k] - sb[k]).abs().max()) for k in sa)

    deps = tv._june_departures(_all_hours(provider))[:10]
    ca, cb = [], []
    for t_dep in deps:
        M, F = provider(t_dep)
        ca += [r["path_cost"] for r in rx.evaluate_ppo(a, M, N_EPS, 0, F)]
        cb += [r["path_cost"] for r in rx.evaluate_ppo(b, M, N_EPS, 0, F)]
    ca, cb = np.array(ca), np.array(cb)
    txt = ["# Reproducibility -- PPO-dist seed 0 retrained with the original code", "",
           f"- weights bit-identical: {identical}   (max |diff| {maxdiff:.3e})",
           f"- Protocol A, first 10 June departures x {N_EPS} episodes: stored {ca.mean():.6f}, "
           f"retrained {cb.mean():.6f}, max |episode diff| {np.abs(ca - cb).max():.3e}", ""]
    (RE / "repro_seed0.md").write_text("\n".join(txt), encoding="utf-8")
    log("\n".join(txt))


def _all_hours(provider):
    return tv._hours_in((np.datetime64("2024-01-01"), np.datetime64("2024-07-01")))


def _control(tag):
    from stable_baselines3 import PPO
    import planners_compare as pc
    import s510g as g
    provider, _ = tv.make_provider()
    cost, fields = tv.mean_janmar_map(provider)
    s_ij, g_ij = rx.latlon_to_ij(*rx.START), rx.latlon_to_ij(*rx.GOAL)
    poly = pc.ij_polyline(rx.dijkstra(cost, s_ij, g_ij))   # same convention as Table 9
    planned = rx.path_cost_nm(poly, cost)[0]
    wp = tv._densify(poly)
    rows = []
    for s in range(10):
        envf = rx.MaritimeEnv(cost, seed=s * 1000, fields=fields)
        exs = []
        for _ in range(N_EPS):
            envf.reset()
            exs.append(rx.path_cost_nm(g._sail(envf, wp)[0], cost)[0])
        m = PPO.load(str(tv.MODELS / f"ppo_static_seed{s}.zip"), device="cpu")
        res = rx.evaluate_ppo(m, cost, N_EPS, s, fields)
        rows.append({"seed": s, "cost": np.mean([r["path_cost"] for r in res]),
                     "arrived": np.mean([r["arrived"] for r in res]), "executed": float(np.mean(exs))})
    with open(RE / f"control_30_{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["seed", "cost", "arrived", "executed"])
        w.writeheader()
        w.writerows(rows)
    c = np.array([r["cost"] for r in rows]); e = np.array([r["executed"] for r in rows])
    arr = 100 * np.mean([r["arrived"] for r in rows])
    gp = 100 * (np.median(c) / planned - 1); ge = 100 * (np.median(c) / e.mean() - 1)
    pp = stats.wilcoxon(c - planned).pvalue if np.ptp(c - planned) > 0 else float("nan")
    pe = stats.wilcoxon(c - e).pvalue if np.ptp(c - e) > 0 else float("nan")
    txt = [f"# Control ({tag}) -- PPO-static on its Jan-Mar mean training map, 10 seeds x {N_EPS} episodes", "",
           f"- Dijkstra planned {planned:.4f}, executed (paired starts) {e.mean():.4f}",
           f"- PPO-static seed means: median {np.median(c):.4f}, mean {c.mean():.4f}, SD {c.std(ddof=1):.4f}, "
           f"arrival {arr:.1f}%",
           f"- gap vs planned  {gp:+.1f}% (Wilcoxon p={pp:.3f});  vs executed {ge:+.1f}% (p={pe:.3f})",
           "- spec gate: +5..8% vs planned at arrival >= 95%", ""]
    (RE / f"control_30_{tag}.md").write_text("\n".join(txt), encoding="utf-8")
    log("\n".join(txt))


def stage_control():
    _control("orig")
    use_land_cost()
    _control("land1")


def stage_evalA():
    use_land_cost()
    import s510g as g
    g.evalA(N_EPS)


def stage_chainB():
    use_land_cost()
    use_replan_on_hour()
    import s510g as g
    import s510h as h
    g.evalB(N_EPS)
    h.B_CSV = RE / "per_episode_B_30.csv"
    h.S_CSV = RE / "static_B_30.csv"
    h.staticB(N_EPS)


def stage_compare():
    def load(p):
        return list(csv.DictReader(open(p, encoding="utf-8")))

    out = ["# Section 5.10 re-check -- original vs re-check", ""]
    for proto, refs in (("A", ("planned", "executed")), ("B", ("frozen", "replan"))):
        old, new = ORIG / f"per_episode_{proto}_30.csv", RE / f"per_episode_{proto}_30.csv"
        if not new.exists():
            out += [f"## Protocol {proto}: re-check output missing", ""]
            continue
        o, n = load(old), load(new)
        key = lambda r: (r["agent"], r["seed"], r["t_dep"])
        od = {key(r): r for r in o}
        same_arr = all(abs(float(r["arrived"]) - float(od[key(r)]["arrived"])) < 1e-9 for r in n)
        out += [f"## Protocol {proto}", "",
                f"- arrival identical to the original run in every (agent, seed, departure): {same_arr}"
                + ("" if same_arr else "  <-- INVESTIGATE: behaviour must not change"), ""]
        out.append("| quantity | original | re-check | change |")
        out.append("|---|---|---|---|")
        for tag in ("dist", "static"):
            so = np.array([np.mean([float(r["cost"]) for r in o if r["agent"] == tag and int(r["seed"]) == s]) for s in range(10)])
            sn = np.array([np.mean([float(r["cost"]) for r in n if r["agent"] == tag and int(r["seed"]) == s]) for s in range(10)])
            out.append(f"| PPO-{tag} median seed | {np.median(so):.4f} | {np.median(sn):.4f} | {100*(np.median(sn)/np.median(so)-1):+.2f}% |")
        for k in refs:
            ro = np.mean([float(r[k]) for r in o if r["agent"] == "dist"])
            rn = np.mean([float(r[k]) for r in n if r["agent"] == "dist"])
            out.append(f"| Dijkstra {k} | {ro:.4f} | {rn:.4f} | {100*(rn/ro-1):+.2f}% |")
        out.append("")
    for f in ("control_30_orig.md", "control_30_land1.md", "repro_seed0.md", "within_voyage_30.md"):
        p = RE / f
        out += [f"## {f}", "", p.read_text(encoding="utf-8") if p.exists() else "(missing)", ""]
    (RE / "recheck_summary.md").write_text("\n".join(out), encoding="utf-8")
    log(f"wrote {RE / 'recheck_summary.md'}")
    if (RE / "per_episode_A_30.csv").exists() and (RE / "per_episode_B_30.csv").exists() \
            and (RE / "static_B_30.csv").exists():
        subprocess.run([sys.executable, str(HERE / "table9_30.py"), str(RE)], check=False)
        log(f"wrote {RE / 'table9_30.md'}")


# ---------------------------------------------------------------- driver
def _pump(proc, name, logf):
    with open(logf, "w", encoding="utf-8") as fh:
        for line in proc.stdout:
            fh.write(line); fh.flush()
            print(f"[{name}] {line}", end="", flush=True)


def stage_all():
    t0 = time.time()
    jobs = []
    for name in ("repro", "evalA", "chainB"):
        p = subprocess.Popen([sys.executable, "-u", __file__, name], cwd=str(HERE),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        th = threading.Thread(target=_pump, args=(p, name, RE / f"log_{name}.txt"), daemon=True)
        th.start()
        jobs.append((name, p, th))
        log(f"started {name} (pid {p.pid})")
    for name, p, th in jobs:
        p.wait(); th.join()
        log(f"{name} finished, exit code {p.returncode}  [{(time.time() - t0) / 60:.0f} min]")
    subprocess.run([sys.executable, "-u", __file__, "control"], cwd=str(HERE), check=False)
    stage_compare()
    log(f"ALL DONE in {(time.time() - t0) / 60:.0f} min -> {RE / 'recheck_summary.md'}")


STAGES = {"repro": stage_repro, "control": stage_control, "evalA": stage_evalA,
          "chainB": stage_chainB, "compare": stage_compare, "all": stage_all}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode not in STAGES:
        raise SystemExit(f"unknown stage {mode!r}; choose from {list(STAGES)}")
    STAGES[mode]()
