"""Robustness to sensor and map errors (not reported in the paper), and computation time (Section 5.9),
environment v3, Normal map.

noise     The PPO agents of the main experiment (10 seeds, results\\experiments\\Normal) and Dijkstra
          (planned route sailed by the waypoint follower of planners_compare.py) under
            GPS error   the agent's observation is computed at a position shifted by a Gaussian error
                        (sigma 0, 50, 100, 200, 500, 1000 m, new error every step); the motion is true
            map error   the agent sees, and Dijkstra plans on, a cost map with a spatially correlated
                        relative error (Gaussian field smoothed over about 3 cells, sigma 0, 10, 20, 30, 50%,
                        clipped to [0, 1], land unchanged); a new field per episode
          Every route is scored on the true map (cost.nm). Same 30 episodes per seed
          (start positions seed * 1000) at every level; error fields from a fixed generator.
latency   Computation time on this PC: plan time of Dijkstra, A*, Theta*, D* Lite and RRT*
          (median of 20 runs, RRT* over 20 seeds), one decision and a full voyage of PPO and of
          every agent of algos_compare.py found (the Module 1 timing needs scripts that are not in this repository
          and is skipped).

  python robust_latency.py noise      # about 20-40 min
  python robust_latency.py latency    # a few minutes
Output: results\\robustness\\ (noise_episodes.csv, summary_noise.md, latency.csv, summary_latency.md)
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as rx         # noqa: E402
import planners_compare as pcmp      # noqa: E402

OUT = Path(rx.RESULTS_DIR) / "robustness"
GPS_M = [0, 50, 100, 200, 500, 1000]
MAP_REL = [0.0, 0.1, 0.2, 0.3, 0.5]
SMOOTH_CELLS = 3.0
NM_M = 1852.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def map_error(cost, rel, rng):
    if rel == 0:
        return cost
    f = gaussian_filter(rng.standard_normal(cost.shape), SMOOTH_CELLS)
    f /= f.std() + 1e-12
    noisy = np.clip(cost * (1.0 + rel * f), 0.0, 1.0).astype(np.float32)
    if rx.NAV is not None:
        noisy[~rx.NAV] = cost[~rx.NAV]
    return noisy


class GpsEnv(rx.MaritimeEnv):
    """The observation is computed at the true position plus a Gaussian error of gps_m metres."""
    gps_m = 0.0

    def _get_obs(self):
        if self.gps_m <= 0:
            return super()._get_obs()
        lat, lon = self.lat, self.lon
        e = self._err.standard_normal(2) * self.gps_m / NM_M / 60.0                # degrees of latitude
        self.lat, self.lon = lat + e[0], lon + e[1] / np.cos(np.radians(lat))
        try:
            return super()._get_obs()
        finally:
            self.lat, self.lon = lat, lon


def run_ppo(model, env, true_cost):
    obs, _ = env.reset(); done = False; info = {"arrived": False}
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(a)); done = term or trunc
    return rx.path_cost_nm(list(env.trajectory) + [rx.GOAL], true_cost)[0], int(info["arrived"])


def noise():
    from stable_baselines3 import PPO
    OUT.mkdir(parents=True, exist_ok=True)
    cost, fields = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
    s, g = pcmp.start_goal()
    rows, t0 = [], time.time()
    models = {k: Path(rx.EXP_DIR) / "Normal" / f"ppo_seed{k}.zip" for k in range(rx.N_SEEDS)}
    models = {k: PPO.load(str(f), device="cpu") for k, f in models.items() if f.exists()}
    log(f"{len(models)} PPO seeds")
    for seed, m in models.items():
        for gps in GPS_M:                                         # GPS error
            env = GpsEnv(cost, seed=seed * 1000, fields=fields)
            env.gps_m, env._err = gps, np.random.default_rng(10_000 + seed)
            for ep in range(rx.N_EVAL_EPISODES):
                c, a = run_ppo(m, env, cost)
                rows.append({"method": "PPO", "error": "GPS", "level": gps, "seed": seed, "episode": ep,
                             "path_cost": c, "arrived": a})
        for rel in MAP_REL:                                       # map error
            rng = np.random.default_rng(20_000 + seed)
            env = rx.MaritimeEnv(cost, seed=seed * 1000, fields=fields)
            for ep in range(rx.N_EVAL_EPISODES):
                env.cost_map = map_error(cost, rel, rng)            # seen by the agent only
                c, a = run_ppo(m, env, cost)
                rows.append({"method": "PPO", "error": "map", "level": rel, "seed": seed, "episode": ep,
                             "path_cost": c, "arrived": a})
        el = time.time() - t0
        log(f"  PPO seed {seed}: done; {el / 60:.1f} min, about {el / (seed + 1) * (len(models) - seed - 1) / 60:.1f} min left")
    for rel in MAP_REL:                                           # Dijkstra on the erroneous map
        rng = np.random.default_rng(30_000)
        for k in range(rx.N_SEEDS * 3):
            noisy = map_error(cost, rel, rng)
            poly = pcmp.ij_polyline(rx.dijkstra(noisy, s, g))
            traj, arr = pcmp.follow(poly, cost, fields, seed=7)
            rows.append({"method": "Dijkstra (executed)", "error": "map", "level": rel, "seed": k // 3, "episode": k % 3,
                         "path_cost": rx.path_cost_nm(traj, cost)[0], "arrived": arr,
                         "planned_cost_true_map": rx.path_cost_nm(poly, cost)[0]})
    E = pd.DataFrame(rows); E.to_csv(OUT / "noise_episodes.csv", index=False)
    summary_noise(E)


def summary_noise(E):
    from scipy import stats
    poly = pcmp.ij_polyline(rx.dijkstra(rx.build_cost_map(**rx.SCENARIOS["Normal"]), *pcmp.start_goal()))
    dij = rx.path_cost_nm(poly, rx.build_cost_map(**rx.SCENARIOS["Normal"]))[0]
    L = ["# Robustness to GPS and cost-map errors (Normal map, environment v3)", "",
         f"Path cost on the true map (cost.nm); planned Dijkstra on the true map = {dij:.3f}. Per seed: mean over "
         f"{rx.N_EVAL_EPISODES} episodes; mean over seeds [95% t-CI]; Wilcoxon of the per-seed means against level 0 "
         "(same seeds and start positions).", ""]
    for (meth, err), d in E.groupby(["method", "error"], sort=False):
        ps = d.groupby(["level", "seed"]).path_cost.mean().unstack(0)
        rows = []
        for lev in ps.columns:
            x = ps[lev].dropna()
            h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            r = {"level": lev, "mean": round(x.mean(), 3), "95% CI": f"[{x.mean() - h:.3f}; {x.mean() + h:.3f}]",
                 "change vs level 0, %": round(100 * (x.mean() / ps[ps.columns[0]].mean() - 1), 2),
                 "arrived, %": round(100 * d[d.level == lev].arrived.mean(), 1)}
            if lev != ps.columns[0] and len(x) > 5 and (x != ps[ps.columns[0]]).any():
                r["Wilcoxon p"] = f"{stats.wilcoxon(x, ps[ps.columns[0]]).pvalue:.4f}"
            rows.append(r)
        unit = "m" if err == "GPS" else "relative sigma"
        L += [f"## {meth}, {err} error ({unit})", "", "```", pd.DataFrame(rows).fillna("").to_string(index=False), "```", ""]
    (OUT / "summary_noise.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary: {OUT / 'summary_noise.md'}")


# ---------------------------------------------------------------- latency
def timeit(fn, n):
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.median(t)), float(np.percentile(t, 90))


def latency():
    OUT.mkdir(parents=True, exist_ok=True)
    cost, fields = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
    s, g = pcmp.start_goal()
    rows = []

    def add(name, what, fn, n):
        med, p90 = timeit(fn, n)
        rows.append({"method": name, "what": what, "median_ms": round(1000 * med, 3), "p90_ms": round(1000 * p90, 3), "runs": n})
        log(f"  {name}, {what}: {1000 * med:.2f} ms")

    add("Dijkstra", "plan", lambda: rx.dijkstra(cost, s, g), 20)
    add("A*", "plan", lambda: rx.astar(cost, s, g), 20)
    add("Theta*", "plan", lambda: pcmp.theta_star(cost, s, g), 20)

    def dstar():
        d = pcmp.DStarLite(cost, s, g); d.compute(); d.path()
    add("D* Lite", "plan", dstar, 20)
    k = iter(range(10_000))
    add("RRT*", "plan (20 seeds)", lambda: pcmp.rrt_star(cost, s, g, seed=next(k)), 20)

    agents = {}
    from stable_baselines3 import PPO
    f = Path(rx.EXP_DIR) / "Normal" / "ppo_seed0.zip"
    if f.exists():
        agents["PPO"] = (PPO.load(str(f), device="cpu"), rx.MaritimeEnv)
    try:
        import algos_compare as ac
        import stable_baselines3 as sb3
        for a in ac.ALL_ALGOS:
            f = ac.result_file("Normal", a, 0).with_suffix(".zip")
            if f.exists():
                agents[a] = (getattr(sb3, ac.SB3_CLASS[a]).load(str(f), device="cpu"), ac.env_class(a))
    except ImportError:
        pass
    sac_f = HERE / "sac_results" / "Normal" / "seed0_actor.pt"
    if sac_f.exists():                                             # SAC-Discrete actor (sac_maritime_baseline.py)
        import torch
        import sac_maritime_baseline as sacb
        actor = sacb.build_agent().actor
        actor.load_state_dict(torch.load(sac_f, map_location="cpu")); actor.eval()

        class SacPolicy:
            def predict(self, o, deterministic=True):
                with torch.no_grad():
                    return int(actor(torch.as_tensor(o).unsqueeze(0)).argmax(1)), None
        agents["SAC-Discrete"] = (SacPolicy(), rx.MaritimeEnv)
    for name, (m, E) in agents.items():
        env = E(cost, seed=0, fields=fields); obs, _ = env.reset()
        add(name, "one decision", lambda: m.predict(obs, deterministic=True), 1000)

        def voyage():
            o, _ = env.reset(); done = False
            while not done:
                a, _ = m.predict(o, deterministic=True)
                o, _, t1, t2, _ = env.step(a if name in ("DDPG", "TD3", "PPO-cont", "SAC-cont") else int(a)); done = t1 or t2
        add(name, "full voyage (decisions + simulation)", voyage, 20)

    try:                                                           # Module 1 forecast of one window (CPU)
        import torch
        v4 = HERE.parent / "rerun_v4_2026-10-22"
        sys.path.insert(0, str(v4))
        import module1_long_horizon as m1
        cfg = json.load(open(v4 / "results_long_horizon" / "config.json"))
        x = np.random.default_rng(0).standard_normal((49, m1.IN_STEPS, len(m1.FEATURES))).astype(np.float32)
        for name in m1.MODELS:
            net = m1.NETS[name](len(m1.FEATURES), cfg["widths"][name]).eval()
            xt = torch.tensor(x)
            with torch.no_grad():
                add(f"Module 1 {name}", "48-h forecast of the grid (49 nodes, CPU)", lambda: net(xt), 200)
    except (ImportError, FileNotFoundError) as e:
        log(f"  Module 1 skipped: {e}")
    T = pd.DataFrame(rows); T.to_csv(OUT / "latency.csv", index=False)
    L = ["# Computation time (environment v3, Normal map)", "",
         f"Processor: {platform.processor() or platform.machine()}; Python {platform.python_version()}; one CPU process. "
         "Median and 90th percentile of repeated runs.", "", "```", T.to_string(index=False), "```", ""]
    (OUT / "summary_latency.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary: {OUT / 'summary_latency.md'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "noise":
        noise()
    elif mode == "summary-noise":
        summary_noise(pd.read_csv(OUT / "noise_episodes.csv"))
    elif mode == "latency":
        latency()
    else:
        raise SystemExit(__doc__)
