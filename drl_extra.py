"""Extra DRL experiments in environment v3: reward ablation (Section 5.6 of the paper) and generalisation
to new routes (not reported in the paper).

ablation  PPO (v3 settings: 1 M steps, best checkpoint, 10 seeds, Normal map) with one reward term
          removed or rescaled at a time; the full reward is the main-experiment agent:
            no_cost       W_COST = 0         (progress and terminal rewards only)
            no_progress   W_PROGRESS = 0     (cost and terminal rewards only)
            no_grounding  R_GROUNDING = 0    (blocked moves into land are not penalised)
            no_arrival    R_ARRIVAL = 0
            cost_x0.5     W_COST = 5
            cost_x2       W_COST = 20
          Every agent is scored with the same metric (path cost on the Normal map, cost.nm), arrival,
          blocked moves into land per episode, voyage length and steps, on the same 30 start
          positions per seed as the main experiment.
od        Generalisation to unseen origin-destination pairs. The v3 agent is trained for one route
          (Port of Houston -> Galveston). Here PPO is trained with a random pair per episode: two
          navigable cells at 10-45 nm, start and goal jittered inside the cell; 2 M steps,
          otherwise v3 settings, 10 seeds. The navigable cells are split once at random into training
          (70%) and test cells; training pairs and the 5 checkpoint-selection pairs use only training
          cells. Test: 40 fixed pairs from test cells only, plus the original route. Each test pair: the OD
          agent, the single-route v3 agent, Dijkstra planned and Dijkstra executed by the waypoint
          follower; gap = path cost / planned Dijkstra - 1.

  python drl_extra.py ablation          # 60 runs in 4 processes, about 6 h, then evaluation + summary
  python drl_extra.py od                # 10 runs x 2 M steps, about 4-5 h, then evaluation + summary
  python drl_extra.py summary-ablation | summary-od
Output: results\\drl_extra\\ (ablation\\, od\\, summary_ablation.md, summary_od.md)
Can be stopped and started again: trained seeds are reused.
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as rx         # noqa: E402
import planners_compare as pcmp      # noqa: E402

OUT = Path(rx.RESULTS_DIR) / "drl_extra"
VARIANTS = {"no_cost": {"W_COST": 0.0}, "no_progress": {"W_PROGRESS": 0.0}, "no_grounding": {"R_GROUNDING": 0.0},
            "no_arrival": {"R_ARRIVAL": 0.0}, "cost_x0.5": {"W_COST": 5.0}, "cost_x2": {"W_COST": 20.0}}
OD_STEPS = 2_000_000
OD_MIN_NM, OD_MAX_NM, OD_TEST, TRAIN_SHARE = 10.0, 45.0, 40, 0.7
N_PROCS, THREADS = int(os.environ.get("DRL_PROCS", 4)), 2      # DRL_PROCS: parallel training processes
BASE_ENV = rx.MaritimeEnv
NAV = rx.NAV if rx.NAV is not None else np.ones((rx.GRID_ROWS, rx.GRID_COLS), bool)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def model_path(exp, var, seed):
    return OUT / exp / var / f"ppo_seed{seed}.zip"


def jobs(exp):
    if exp == "ablation":
        return [("ablation", v, s) for s in range(rx.N_SEEDS) for v in VARIANTS]
    return [("od", "od", s) for s in range(rx.N_SEEDS)]


# ---------------------------------------------------------------- origin-destination pairs
def cell_split():
    cells = np.argwhere(NAV)
    rng = np.random.default_rng(2024)
    train = rng.random(len(cells)) < TRAIN_SHARE
    return cells[train], cells[~train]


def sample_pair(cells, rng):
    while True:
        a, b = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        p, q = rx.ij_to_latlon(a[0] + 0.5, a[1] + 0.5), rx.ij_to_latlon(b[0] + 0.5, b[1] + 0.5)
        if OD_MIN_NM <= rx.haversine(*p, *q) <= OD_MAX_NM:
            return (float(p[0]), float(p[1])), (float(q[0]), float(q[1]))


def test_pairs():
    _, test_cells = cell_split()
    rng = np.random.default_rng(777)
    return [(rx.START, rx.GOAL)] + [sample_pair(test_cells, rng) for _ in range(OD_TEST)]


def set_route(start, goal):
    """run_experiments reads START and GOAL as module globals (reset, observation, reward)."""
    rx.START, rx.GOAL = tuple(start), tuple(goal)


class FixedRouteEnv(BASE_ENV):
    """MaritimeEnv for one given pair (evaluation)."""

    def __init__(self, cost_map, seed=None, fields=None, start=None, goal=None):
        super().__init__(cost_map, seed=seed, fields=fields)
        self.start, self.goal = start, goal

    def reset(self, seed=None, options=None):
        set_route(self.start, self.goal)
        return super().reset(seed=seed, options=options)

    def step(self, action):
        set_route(self.start, self.goal)
        return super().step(action)


class RandomRouteEnv(BASE_ENV):
    """MaritimeEnv with a new random pair from the training cells in every episode."""
    cells = None

    def __init__(self, cost_map, seed=None, fields=None):
        super().__init__(cost_map, seed=seed, fields=fields)
        self._pair_rng = np.random.default_rng(None if seed is None else seed + 99)
        self.start, self.goal = rx.START, rx.GOAL
        self._val, self._k = None, 0
        if seed is not None and seed % 1000 == 777:      # checkpoint-selection env of rx.train_ppo_seed: fixed pairs
            r = np.random.default_rng(555)
            self._val = [sample_pair(self.cells, r) for _ in range(rx.N_EVAL_CKPT)]

    def reset(self, seed=None, options=None):
        if self._val is not None:
            self.start, self.goal = self._val[self._k % len(self._val)]; self._k += 1
        else:
            self.start, self.goal = sample_pair(self.cells, self._pair_rng)
        set_route(self.start, self.goal)
        return super().reset(seed=seed, options=options)

    def step(self, action):
        set_route(self.start, self.goal)
        return super().step(action)


# ---------------------------------------------------------------- training
def train_job(exp, var, seed):
    import torch
    torch.set_num_threads(THREADS)
    cost, fields = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
    path = model_path(exp, var, seed); path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if exp == "ablation":
        for k, v in VARIANTS[var].items():
            setattr(rx, k, v)                        # read by MaritimeEnv.step at run time
        rx.train_ppo_seed(cost, seed, rx.PPO_TIMESTEPS, path, fields=fields)
    else:
        RandomRouteEnv.cells = cell_split()[0]
        rx.MaritimeEnv = RandomRouteEnv              # training and checkpoint selection on random training pairs
        rx.train_ppo_seed(cost, seed, OD_STEPS, path, fields=fields)
    print(f"{exp} {var} seed {seed} trained [{(time.time() - t0) / 60:.0f} min]", flush=True)


def proc(exp, idx):
    for j in jobs(exp)[idx::N_PROCS]:
        if not model_path(*j).exists():
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "job", *map(str, j)], check=True)


def train_all(exp):
    logs = Path(rx.ROOT) / "logs"; logs.mkdir(exist_ok=True)
    J = jobs(exp)
    log(f"{exp}: {len(J)} training runs, {sum(not model_path(*j).exists() for j in J)} to do, {N_PROCS} processes")
    procs = []
    for p in range(N_PROCS):
        f = open(logs / f"drl_extra_{exp}_{p}.log", "w")
        procs.append((subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "proc", exp, str(p)],
                                       stdout=f, stderr=subprocess.STDOUT), f))
    t0 = time.time()
    total = rx.PPO_TIMESTEPS if exp == "ablation" else OD_STEPS
    while any(p.poll() is None for p, _ in procs):
        time.sleep(60)
        done, running = 0, []
        for j in J:
            if model_path(*j).exists():
                done += 1; continue
            mf = model_path(*j).with_name(model_path(*j).stem + "_monitor.monitor.csv")
            if mf.exists():
                try:
                    n = pd.read_csv(mf, skiprows=1)["l"].sum()
                    running.append(f"{j[1]} s{j[2]} {100 * n / total:3.0f}%")
                except Exception:
                    pass
        print(f"--- {time.strftime('%H:%M')} ({(time.time() - t0) / 60:.0f} min)  done {done}/{len(J)}  "
              f"running: {'; '.join(running)}", flush=True)
    bad = [i for i, (p, _) in enumerate(procs) if p.wait() != 0]
    for _, f in procs:
        f.close()
    if bad:
        raise SystemExit(f"training failed, see logs\\drl_extra_{exp}_*.log")


# ---------------------------------------------------------------- evaluation
def episode(model, env, true_cost):
    obs, _ = env.reset(); done = False; info = {"arrived": False}; blocked = 0; steps = 0
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(a)); done = term or trunc
        blocked += int(info.get("grounded", False)); steps += 1
    pc, nm = rx.path_cost_nm(list(env.trajectory) + [rx.GOAL], true_cost)
    return {"path_cost": pc, "path_nm": nm, "arrived": int(info["arrived"]), "blocked_moves": blocked, "steps": steps}


def eval_ablation():
    from stable_baselines3 import PPO
    cost, fields = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
    rows = []
    agents = {"full (main experiment)": {s: Path(rx.EXP_DIR) / "Normal" / f"ppo_seed{s}.zip" for s in range(rx.N_SEEDS)}}
    for v in VARIANTS:
        agents[v] = {s: model_path("ablation", v, s) for s in range(rx.N_SEEDS)}
    for name, files in agents.items():
        for s, f in files.items():
            if not f.exists():
                continue
            m = PPO.load(str(f), device="cpu")
            env = rx.MaritimeEnv(cost, seed=s * 1000, fields=fields)
            for ep in range(rx.N_EVAL_EPISODES):
                rows.append({"variant": name, "seed": s, "episode": ep, **episode(m, env, cost)})
        log(f"  evaluated: {name}")
    pd.DataFrame(rows).to_csv(OUT / "ablation_episodes.csv", index=False)
    summary_ablation()


def summary_ablation():
    from scipy import stats
    E = pd.read_csv(OUT / "ablation_episodes.csv")
    dij = rx.path_cost_nm(pcmp.ij_polyline(rx.dijkstra(rx.build_cost_map(**rx.SCENARIOS["Normal"]), *pcmp.start_goal())),
                          rx.build_cost_map(**rx.SCENARIOS["Normal"]))[0]
    ref = E[E.variant == "full (main experiment)"].groupby("seed").path_cost.mean()
    rows = []
    for v, d in E.groupby("variant", sort=False):
        ps = d.groupby("seed").path_cost.mean()
        h = stats.t.ppf(0.975, len(ps) - 1) * ps.std(ddof=1) / np.sqrt(len(ps)) if len(ps) > 1 else np.nan
        r = {"variant": v, "seeds": len(ps), "path cost": f"{ps.mean():.3f} [{ps.mean() - h:.3f}; {ps.mean() + h:.3f}]",
             "median": round(ps.median(), 3), "vs Dijkstra, %": round(100 * (ps.median() / dij - 1), 1),
             "arrived, %": round(100 * d.arrived.mean(), 1), "blocked moves / ep.": round(d.blocked_moves.mean(), 2),
             "length, nm": round(d.path_nm.median(), 1), "steps": round(d.steps.median(), 0)}
        if v != "full (main experiment)" and len(ps) > 1 and len(ref) > 1:
            r["MW p vs full"] = f"{stats.mannwhitneyu(ps, ref).pvalue:.3g}"
        rows.append(r)
    L = ["# Reward ablation, PPO in environment v3 (Normal map)", "",
         f"Each row: one reward term removed or rescaled, everything else as the main experiment (1 M steps, best "
         f"checkpoint, {rx.N_SEEDS} seeds x {rx.N_EVAL_EPISODES} episodes). Path cost on the Normal map (cost.nm), "
         f"route completed to the goal; per-seed mean, mean over seeds [95% t-CI]; planned Dijkstra = {dij:.3f}. "
         "Mann-Whitney U against the full reward (independent training runs).", "",
         "Variants: " + "; ".join(f"{k}: {', '.join(f'{a} = {b}' for a, b in v.items())}" for k, v in VARIANTS.items()), "",
         "```", pd.DataFrame(rows).fillna("").to_string(index=False), "```", ""]
    (OUT / "summary_ablation.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary: {OUT / 'summary_ablation.md'}")


def eval_od():
    from stable_baselines3 import PPO
    cost, fields = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
    pairs = test_pairs()
    agents = {"PPO trained on random routes": {s: model_path("od", "od", s) for s in range(rx.N_SEEDS)},
              "PPO v3 (one route)": {s: Path(rx.EXP_DIR) / "Normal" / f"ppo_seed{s}.zip" for s in range(rx.N_SEEDS)}}
    models = {(n, s): PPO.load(str(f), device="cpu") for n, fs in agents.items() for s, f in fs.items() if f.exists()}
    rows, t0 = [], time.time()
    for k, (a, b) in enumerate(pairs):
        set_route(a, b)
        s_ij, g_ij = tuple(map(int, rx.latlon_to_ij(*a))), tuple(map(int, rx.latlon_to_ij(*b)))
        dpath = rx.dijkstra(cost, s_ij, g_ij)
        if not dpath:
            continue
        poly = pcmp.ij_polyline(dpath)
        dplan = rx.path_cost_nm(poly, cost)[0]
        traj, arr = pcmp.follow(poly, cost, fields, seed=7)
        base = {"pair": k, "start_lat": a[0], "start_lon": a[1], "goal_lat": b[0], "goal_lon": b[1],
                "straight_nm": rx.haversine(*a, *b), "dijkstra_planned": dplan}
        rows.append(base | {"method": "Dijkstra executed", "seed": -1, "path_cost": rx.path_cost_nm(traj, cost)[0],
                            "arrived": arr})
        for (n, s), m in models.items():
            env = FixedRouteEnv(cost, seed=s * 1000 + k, fields=fields, start=a, goal=b)
            for ep in range(3):
                rows.append(base | {"method": n, "seed": s, **episode(m, env, cost)})
        if (k + 1) % 5 == 0 or k + 1 == len(pairs):
            el = time.time() - t0
            log(f"  pairs {k + 1}/{len(pairs)}; {el / 60:.1f} min, about {el / (k + 1) * (len(pairs) - k - 1) / 60:.1f} min left")
    set_route(pairs[0][0], pairs[0][1])
    pd.DataFrame(rows).to_csv(OUT / "od_episodes.csv", index=False)
    summary_od()


def summary_od():
    from scipy import stats
    E = pd.read_csv(OUT / "od_episodes.csv")
    E["gap_pct"] = 100 * (E.path_cost / E.dijkstra_planned - 1)
    L = ["# Generalisation to unseen origin-destination pairs (environment v3, Normal map)", "",
         f"{E.pair.nunique()} test pairs (pair 0 = the original route Port of Houston -> Galveston; the others from "
         f"test cells never used in training, {OD_MIN_NM:.0f}-{OD_MAX_NM:.0f} nm apart). Gap = path cost / planned "
         f"Dijkstra of the pair - 1 (%). Agents: {rx.N_SEEDS} seeds x 3 episodes per pair. Per-seed values = mean over the pairs.", ""]
    rows = []
    for m, d in E.groupby("method", sort=False):
        ps = d[d.pair > 0].groupby("seed").gap_pct.mean()
        rows.append({"method": m, "gap on new pairs, mean %": round(d[d.pair > 0].gap_pct.mean(), 1),
                     "median %": round(d[d.pair > 0].gap_pct.median(), 1),
                     "arrived on new pairs, %": round(100 * d[d.pair > 0].arrived.mean(), 1),
                     "worst seed, mean gap %": round(ps.max(), 1) if len(ps) else np.nan,
                     "gap on the original route, %": round(d[d.pair == 0].gap_pct.mean(), 1),
                     "arrived on the original route, %": round(100 * d[d.pair == 0].arrived.mean(), 1)})
    L += ["```", pd.DataFrame(rows).to_string(index=False), "```", ""]
    a = E[(E.method == "PPO trained on random routes") & (E.pair > 0)].groupby("seed").gap_pct.mean()
    b = E[(E.method == "PPO v3 (one route)") & (E.pair > 0)].groupby("seed").gap_pct.mean()
    if len(a) > 1 and len(b) > 1:
        L.append(f"Random-route PPO vs one-route PPO on new pairs (per-seed mean gap): Mann-Whitney p = "
                 f"{stats.mannwhitneyu(a, b).pvalue:.3g}")
    od = E[(E.method == "PPO trained on random routes") & (E.pair > 0)].groupby("pair")
    ex = E[(E.method == "Dijkstra executed") & (E.pair > 0)].set_index("pair")
    pp = pd.DataFrame({"agent": od.path_cost.mean(), "exec": ex.path_cost}).dropna()
    if len(pp) > 5:
        L.append(f"Random-route PPO (mean over seeds) vs executed Dijkstra, paired by pair: mean difference "
                 f"{(pp.agent - pp.exec).mean():+.3f} cost.nm, Wilcoxon p = {stats.wilcoxon(pp.agent, pp.exec).pvalue:.3g}; "
                 f"agent cheaper on {int((pp.agent < pp.exec).sum())}/{len(pp)} pairs")
    L.append("")
    (OUT / "summary_od.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary: {OUT / 'summary_od.md'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "ablation":
        train_all("ablation"); eval_ablation()
    elif mode == "od":
        train_all("od"); eval_od()
    elif mode == "proc":
        proc(sys.argv[2], int(sys.argv[3]))
    elif mode == "job":
        train_job(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif mode == "eval-ablation":
        eval_ablation()
    elif mode == "eval-od":
        eval_od()
    elif mode == "summary-ablation":
        summary_ablation()
    elif mode == "summary-od":
        summary_od()
    else:
        raise SystemExit(__doc__)
