"""
s510e.py  --  Section 5.10 "Unseen and time-varying cost maps", INSIDE the paper's code.

Everything runs on the paper's grid, navigability mask, Dijkstra, pure-pursuit follower (3 nm)
and path-integrated scoring from run_experiments.py -- NONE of which is modified. The only new
pieces are:
  * map_provider(hour): the hourly fixed-scale cost map on the PAPER's grid, built from the hourly
    ERA5 reader of the add-on (tv_config.Era5Store) retargeted to the paper's cell centres, with the
    paper's AIS traffic field (from build_cost_map) and the paper's navigability mask (rx.NAV).
  * TimeVaryingEnv(MaritimeEnv): two optional hooks -- reset() takes a map from the provider
    (random hour for PPO-dist, departure hour for eval); step() swaps the map by simulated time
    (protocol B). Everything else is inherited unchanged.

Run order (STAGED -- stop if a gate fails):
    python s510e.py validate     # grid/scoring gates, no training. RUN THIS FIRST.
    python s510e.py smoke        # + train 1 PPO-static seed (~40 min), report planner gap
    python s510e.py train        # full: 10 PPO-static + 10 PPO-dist seeds, entropy 0.01
    python s510e.py eval         # protocols A/B vs Dijkstra planned/executed/frozen/replan
"""
import os
import sys
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as rx                      # paper: grid, NAV, env, dijkstra, follower, scoring

# hourly ERA5 reader + bilinear/helpers (grid-agnostic), see era5_hourly.py
from era5_hourly import Era5Store, _bilinear, _nearest   # noqa: E402

OUT = Path(rx.RESULTS_DIR) / "section510"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = OUT / "models"; MODELS.mkdir(exist_ok=True)

# ---- paper grid cell centres (node convention, south-up, LON_MIN = -95.5) -------------------
PLAT = rx.LAT_MIN + np.arange(rx.GRID_ROWS) / (rx.GRID_ROWS - 1) * (rx.LAT_MAX - rx.LAT_MIN)  # ascending (south->north)
PLON = rx.LON_MIN + np.arange(rx.GRID_COLS) / (rx.GRID_COLS - 1) * (rx.LON_MAX - rx.LON_MIN)
NAV = rx.NAV
GSIG = 1.5                                          # paper Gaussian smoothing sigma (cells)
W_FUEL, W_RISK, W_TIME = rx.WEIGHTS["alpha"], rx.WEIGHTS["beta"], rx.WEIGHTS["gamma"]

JANMAR = (np.datetime64("2024-01-01"), np.datetime64("2024-03-20"))   # paper traffic/mean window
WREF_WIN = (np.datetime64("2024-01-01"), np.datetime64("2024-05-01")) # Jan-Apr (fixed W_ref)
DIST_WIN = (np.datetime64("2024-01-01"), np.datetime64("2024-05-01")) # PPO-dist training pool
EVAL_MONTH = 6                                      # held-out June
ENT_COEF = 0.01

_store = None
def store():
    global _store
    if _store is None:
        _store = Era5Store()
    return _store


def _hour_fields(hour):
    """Wind speed and Hs on the PAPER grid at `hour` (bilinear from ERA5 to PLAT/PLON)."""
    s = store()
    iw = _nearest(s.wind_times, hour)
    u = _bilinear(s.wind_lat, s.wind_lon, s.u10[iw], PLAT, PLON)
    v = _bilinear(s.wind_lat, s.wind_lon, s.v10[iw], PLAT, PLON)
    iv = _nearest(s.wave_times, hour)
    hs = _bilinear(s.wave_lat, s.wave_lon, s.swh[iv], PLAT, PLON)
    ws = np.sqrt(u * u + v * v).astype(np.float32)
    return ws, hs.astype(np.float32)


def _paper_sog():
    """Paper AIS traffic-speed field on the paper grid (knots), from build_cost_map(Normal)."""
    _, fld = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)   # fld = [ws/15, hs/3, sog/15]
    return (np.asarray(fld)[2] * 15.0).astype(np.float32)


def _hours_in(win):
    s = store()
    t = s.times
    sel = (t >= np.datetime64(win[0], "h")) & (t < np.datetime64(win[1], "h"))
    return list(t[sel])


def _scaling_constants(sog):
    """Fixed-scale constants on the paper grid (cached): W_ref (99th pct wind, Jan-Apr) + f_time range."""
    p = OUT / "scaling_constants.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    print("[scaling] computing W_ref over Jan-Apr (one-off) ...", flush=True)
    ws_vals = []
    for h in _hours_in(WREF_WIN):
        ws, _ = _hour_fields(h)
        ws_vals.append(ws[NAV])
    w_ref = float(np.percentile(np.concatenate(ws_vals), 99.0))
    ftime_raw = 12.0 / np.maximum(sog, 0.5)
    const = {"W_ref": w_ref,
             "f_time_min": float(ftime_raw[NAV].min()),
             "f_time_max": float(ftime_raw[NAV].max()),
             "navigable_cells": int(NAV.sum())}
    p.write_text(json.dumps(const, indent=2), encoding="utf-8")
    print(f"[scaling] W_ref={w_ref:.3f}  f_time=[{const['f_time_min']:.3f},{const['f_time_max']:.3f}]  "
          f"nav={const['navigable_cells']}", flush=True)
    return const


def _compose(ws, hs, sog, const):
    """Fixed-scale composite cost on the paper grid. Finite everywhere (land handled by NAV in the
    env/Dijkstra, exactly like the paper's Normal map); NOT min-max per map, so hours are comparable."""
    f_fuel = np.minimum((ws ** 2) / (const["W_ref"] ** 2), 1.0)
    f_risk = 1.0 / (1.0 + np.exp(-4.0 * (hs - 1.5)))
    ftime_raw = 12.0 / np.maximum(sog, 0.5)
    denom = max(const["f_time_max"] - const["f_time_min"], 1e-8)
    f_time = np.clip((ftime_raw - const["f_time_min"]) / denom, 0.0, 1.0)
    C = W_FUEL * f_fuel + W_RISK * f_risk + W_TIME * f_time
    return gaussian_filter(C.astype(np.float64), sigma=GSIG).astype(np.float32)


def make_provider():
    """Return (provider(hour)->(cost, fields), list_of_hours). Cached per hour."""
    sog = _paper_sog()
    const = _scaling_constants(sog)
    cache = {}

    def provider(hour):
        key = np.datetime64(hour, "h")
        hit = cache.get(key)
        if hit is None:
            ws, hs = _hour_fields(key)
            cost = _compose(ws, hs, sog, const)
            fields = np.stack([ws / 15.0, hs / 3.0, sog / 15.0]).astype(np.float32)
            hit = (cost, fields)
            cache[key] = hit
        return hit

    return provider, _hours_in((np.datetime64("2024-01-01"), np.datetime64("2024-07-01")))


def mean_janmar_map(provider):
    """Jan-Mar time-mean fixed-scale cost + fields (PPO-static training map + control)."""
    p = OUT / "jan_mar_mean.npz"
    if p.exists():
        d = np.load(p)
        return d["cost"], d["fields"]
    sog = _paper_sog()
    const = _scaling_constants(sog)
    acc_ws = np.zeros((rx.GRID_ROWS, rx.GRID_COLS)); acc_hs = np.zeros_like(acc_ws); n = 0
    for h in _hours_in(JANMAR):
        ws, hs = _hour_fields(h); acc_ws += ws; acc_hs += hs; n += 1
    ws = (acc_ws / max(n, 1)).astype(np.float32); hs = (acc_hs / max(n, 1)).astype(np.float32)
    cost = _compose(ws, hs, sog, const)
    fields = np.stack([ws / 15.0, hs / 3.0, sog / 15.0]).astype(np.float32)
    np.savez(p, cost=cost, fields=fields)
    print(f"[mean] Jan-Mar mean map over {n} hours: cost mean {np.mean(cost[NAV]):.4f}", flush=True)
    return cost, fields


# ===========================================================================
# Time-aware env: two optional hooks, everything else inherited from the paper
# ===========================================================================
class TimeVaryingEnv(rx.MaritimeEnv):
    def __init__(self, provider, hours, t_dep=None, mode="A", seed=None):
        self.provider = provider
        self.hours = list(hours)
        self.mode = mode                                   # "A" frozen | "B" hourly | "dist" random-hour training
        self._hrng = np.random.default_rng(seed)
        self.t_dep = np.datetime64(t_dep if t_dep is not None else self.hours[0], "h")
        c, f = provider(self.t_dep)
        super().__init__(cost_map=c, fields=f, seed=seed)

    def reset(self, seed=None, options=None):
        if self.mode == "dist":
            h = self.hours[int(self._hrng.integers(len(self.hours)))]
        else:
            h = self.t_dep
        self.cost_map, self.fields = self.provider(h)
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.mode == "B":
            cur = self.t_dep + np.timedelta64(int(self.step_n * rx.DT_HOURS), "h")
            self.cost_map, self.fields = self.provider(cur)
        return super().step(action)


# ===========================================================================
# Gates
# ===========================================================================
def _planned(cost):
    s = rx.latlon_to_ij(*rx.START); g = rx.latlon_to_ij(*rx.GOAL)
    path = rx.dijkstra(cost, s, g)
    return rx.path_cost_nm(rx.grid_path_latlons(path), cost)[0], s, g


def validate():
    print("=" * 64)
    print("GATE 1 -- paper's own Normal map through the paper's Dijkstra (regression)")
    cost_n = rx.build_cost_map(**rx.SCENARIOS["Normal"])
    planned_n, s, g = _planned(cost_n)
    print(f"  Dijkstra planned on Normal = {planned_n:.4f}   (must be ~2.642)")
    print(f"  START cell {s} nav={bool(NAV[s])}   GOAL cell {g} nav={bool(NAV[g])}   nav cells={int(NAV.sum())}")

    print("=" * 64)
    print("GATE 2 -- provider map on the PAPER grid")
    provider, hours = make_provider()
    print(f"  provider hours available: {len(hours)}  ({hours[0]} .. {hours[-1]})")
    cost_m, _ = mean_janmar_map(provider)
    planned_m, _, _ = _planned(cost_m)
    finite = np.isfinite(cost_m).all()
    print(f"  Jan-Mar mean provider map: cost mean {np.mean(cost_m[NAV]):.4f}  sd {np.std(cost_m[NAV]):.4f}  "
          f"finite_everywhere={finite}")
    print(f"  Dijkstra planned on provider mean map = {planned_m:.4f}")
    # one sample June hour, to confirm time-varying provider works
    june = [h for h in hours if (h.astype('datetime64[M]').astype(int) % 12 + 1) == EVAL_MONTH]
    ch, _ = provider(june[0])
    pj, _, _ = _planned(ch)
    print(f"  sample June hour {june[0]}: Dijkstra planned {pj:.4f}  (June hours: {len(june)})")
    print("=" * 64)
    print("If GATE 1 ~ 2.642 and GATE 2 numbers are finite/sane -> proceed to:  python s510e.py smoke")


# ===========================================================================
# Training (paper's PPO config + entropy 0.01) and smoke test
# ===========================================================================
def _train(make_env, seed, save_path, timesteps=None):
    """Mirror of run_experiments.train_ppo_seed, but takes an env factory (so PPO-dist can use the
    time-varying env) and adds entropy 0.01. Same PPO config and checkpoint selection otherwise."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.utils import set_random_seed
    timesteps = timesteps or rx.PPO_TIMESTEPS
    set_random_seed(seed)
    vec = VecMonitor(DummyVecEnv([(lambda r=r: make_env(seed + r)) for r in range(rx.N_ENVS)]),
                     filename=str(save_path.with_suffix("")) + "_monitor")
    model = PPO("MlpPolicy", vec, learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=10,
                gamma=0.99, clip_range=0.2, ent_coef=ENT_COEF, verbose=0, seed=seed, device="cpu")
    best = save_path.parent / (save_path.stem + "_best")
    cb = EvalCallback(make_env(seed * 1000 + 777), n_eval_episodes=rx.N_EVAL_CKPT,
                      eval_freq=max(1, rx.EVAL_EVERY // rx.N_ENVS),
                      best_model_save_path=str(best), log_path=str(best), deterministic=True, verbose=0)
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=cb, progress_bar=False)
    vec.close()
    if (best / "best_model.zip").exists():
        model = PPO.load(str(best / "best_model.zip"), device="cpu")
    model.save(str(save_path))
    print(f"  trained {save_path.stem} in {(time.time() - t0) / 60:.1f} min", flush=True)
    return model


def _dijkstra_refs(cost, fields, follower_seed=7):
    """Paper's Dijkstra planned (polyline cost) and executed (pure-pursuit follower, 3 nm) on `cost`."""
    s = rx.latlon_to_ij(*rx.START); g = rx.latlon_to_ij(*rx.GOAL)
    poly = rx.grid_path_latlons(rx.dijkstra(cost, s, g))
    planned = rx.path_cost_nm(poly, cost)[0]
    executed = None
    try:
        import planners_compare as pc
        traj, _ = pc.follow(poly, cost, fields, seed=follower_seed)
        executed = rx.path_cost_nm(traj, cost)[0]
    except Exception as e:
        print(f"  [executed follower skipped: {e}]", flush=True)
    return planned, executed


def smoke():
    provider, hours = make_provider()
    mean_cost, mean_fields = mean_janmar_map(provider)
    planned, executed = _dijkstra_refs(mean_cost, mean_fields)
    msg = f"[smoke] Jan-Mar mean map: Dijkstra planned {planned:.3f}"
    if executed is not None:
        msg += f", executed {executed:.3f}"
    print(msg, flush=True)

    seed = 0
    sp = MODELS / f"ppo_static_seed{seed}"
    print(f"[smoke] training PPO-static seed {seed} (entropy {ENT_COEF}) on the mean map ~40 min ...", flush=True)
    model = _train(lambda sd: rx.MaritimeEnv(mean_cost, seed=sd, fields=mean_fields), seed, sp)

    res = rx.evaluate_ppo(model, mean_cost, rx.N_EVAL_EPISODES, seed, mean_fields)
    costs = np.array([r["path_cost"] for r in res])
    arr = 100.0 * float(np.mean([r["arrived"] for r in res]))
    print("=" * 60)
    print("SMOKE -- PPO-static seed 0 on the Jan-Mar mean map (paper's code)")
    print("=" * 60)
    print(f"  cost mean {costs.mean():.3f}  median {np.median(costs):.3f}  arrival {arr:.1f}%")
    print(f"  Dijkstra planned  {planned:.3f}  -> gap median {100 * (np.median(costs) / planned - 1):+.1f}%")
    if executed is not None:
        print(f"  Dijkstra executed {executed:.3f}  -> gap median {100 * (np.median(costs) / executed - 1):+.1f}%")
    print("  expect +3..+9% vs planned (Section 5.9 band) at ~100% arrival")
    print("=" * 60)


def train():
    """Train 10 PPO-static (Jan-Mar mean map) + 10 PPO-dist (random hourly Jan-Apr map) seeds,
    entropy 0.01, paper PPO config. Resumable: existing models are skipped."""
    provider, _ = make_provider()
    mean_cost, mean_fields = mean_janmar_map(provider)
    dist_hours = _hours_in(DIST_WIN)
    print(f"[train] PPO-dist pool: {len(dist_hours)} hourly maps (Jan-Apr)", flush=True)

    # fast fail: exercise the time-varying env before committing hours to training
    print("[train] dist-env self-check ...", flush=True)
    _e = TimeVaryingEnv(provider, dist_hours, mode="dist", seed=0)
    _o, _ = _e.reset()
    assert _o.shape == (18,), f"obs shape {_o.shape}"
    for _ in range(5):
        _o, _r, _t, _tr, _i = _e.step(_e.action_space.sample())
        if _t or _tr:
            _e.reset()
    print("[train] dist-env OK (obs 18-dim, steps run, map swaps per reset)", flush=True)

    seeds = list(range(10))
    t0 = time.time()
    for variant in ("static", "dist"):
        for seed in seeds:
            sp = MODELS / f"ppo_{variant}_seed{seed}"
            if sp.with_suffix(".zip").exists():
                print(f"[skip] {sp.stem} (already trained)", flush=True)
                continue
            if variant == "static":
                def make_env(sd): return rx.MaritimeEnv(mean_cost, seed=sd, fields=mean_fields)
            else:
                def make_env(sd): return TimeVaryingEnv(provider, dist_hours, mode="dist", seed=sd)
            print(f"[train] ppo_{variant} seed {seed} ...  [{(time.time()-t0)/60:.0f} min elapsed]", flush=True)
            _train(make_env, seed, sp)
    print(f"[train] all done in {(time.time()-t0)/60:.0f} min -> next: python s510e.py eval", flush=True)


# ===========================================================================
# Evaluation -- Protocol A (unseen frozen maps). Uses the paper's evaluate_ppo,
# dijkstra and follow; the frozen map per departure is just a static map, so no
# time-varying env is needed here (that is Protocol B).
# ===========================================================================
def _june_departures(hours):
    june = [h for h in hours if (h.astype("datetime64[M]").astype(int) % 12 + 1) == EVAL_MONTH]
    return [h for h in june if int(h.astype("datetime64[h]").astype("int64")) % 6 == 0]  # every 6 h -> 120


def _load_models():
    from stable_baselines3 import PPO
    miss = [f"ppo_{v}_seed{s}" for v in ("static", "dist") for s in range(10)
            if not (MODELS / f"ppo_{v}_seed{s}.zip").exists()]
    if miss:
        raise SystemExit(f"[eval] missing models: {miss}\n  finish training first: python s510e.py train")
    st = [PPO.load(str(MODELS / f"ppo_static_seed{s}.zip"), device="cpu") for s in range(10)]
    di = [PPO.load(str(MODELS / f"ppo_dist_seed{s}.zip"), device="cpu") for s in range(10)]
    return st, di


def eval_protocolA():
    import csv
    import planners_compare as pc
    provider, hours = make_provider()
    deps = _june_departures(hours)
    print(f"[evalA] {len(deps)} June departures (held-out month, every 6 h)", flush=True)
    static, dist = _load_models()
    s_ij = rx.latlon_to_ij(*rx.START); g_ij = rx.latlon_to_ij(*rx.GOAL)

    ep = OUT / "per_episode_A.csv"
    with open(ep, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["agent", "seed", "t_dep", "cost", "arrived", "planned", "executed"])
        for di, t_dep in enumerate(deps):
            M, F = provider(t_dep)
            poly = pc.ij_polyline(rx.dijkstra(M, s_ij, g_ij))   # paper's polyline convention
            planned = rx.path_cost_nm(poly, M)[0]
            try:
                ftraj, _ = pc.follow(poly, M, F, seed=7)         # paper's follower seed (Tables 4-8)
                executed = rx.path_cost_nm(ftraj, M)[0]
            except Exception as e:
                executed = float("nan")
                print(f"  [executed skipped: {e}]", flush=True)
            for seed in range(10):
                for model, tag in ((static[seed], "static"), (dist[seed], "dist")):
                    r = rx.evaluate_ppo(model, M, 1, seed, F)[0]
                    w.writerow([tag, seed, str(t_dep), round(r["path_cost"], 6), int(r["arrived"]),
                                round(planned, 6), round(executed, 6)])
            if (di + 1) % 20 == 0:
                print(f"  {di + 1}/{len(deps)} departures", flush=True)
    _summary_A(ep)


def _summary_A(ep_csv):
    import csv
    from scipy import stats
    rows = list(csv.DictReader(open(ep_csv, encoding="utf-8")))
    for r in rows:
        r["cost"] = float(r["cost"]); r["seed"] = int(r["seed"])
        r["planned"] = float(r["planned"]); r["executed"] = float(r["executed"]); r["arrived"] = int(r["arrived"])
    planned = float(np.mean([r["planned"] for r in rows]))
    executed = float(np.nanmean([r["executed"] for r in rows]))

    def seed_means(tag):
        return np.array([np.mean([r["cost"] for r in rows if r["agent"] == tag and r["seed"] == s])
                         for s in range(10)])

    def arr(tag):
        return 100.0 * np.mean([r["arrived"] for r in rows if r["agent"] == tag])

    out = ["# Section 5.10 -- Protocol A (unseen frozen June maps), paper's env/Dijkstra/follower", "",
           f"- Departures: {len({r['t_dep'] for r in rows})}  |  seeds: 10  |  1 episode per (seed, departure)",
           f"- Dijkstra planned (mean) {planned:.4f}   executed (mean) {executed:.4f}", ""]
    for tag in ("dist", "static"):
        sm = seed_means(tag); a = arr(tag)
        gp = 100.0 * (np.median(sm) / planned - 1.0)
        ge = 100.0 * (np.median(sm) / executed - 1.0)
        wp = stats.wilcoxon(sm - planned).pvalue if np.ptp(sm - planned) > 0 else float("nan")
        we = stats.wilcoxon(sm - executed).pvalue if np.ptp(sm - executed) > 0 else float("nan")
        out += [f"## PPO-{tag}",
                f"- seed-mean cost: median {np.median(sm):.4f}  mean {sm.mean():.4f}  SD {sm.std(ddof=1):.4f}  arrival {a:.1f}%",
                f"- gap vs planned:  median {gp:+.1f}%  (Wilcoxon over 10 seeds p={wp:.3f})",
                f"- gap vs executed: median {ge:+.1f}%  (Wilcoxon p={we:.3f})", ""]
    mw = stats.mannwhitneyu(seed_means("static"), seed_means("dist")).pvalue
    out += [f"## PPO-static vs PPO-dist", f"- Mann-Whitney over seed means: p={mw:.4f}", ""]
    (OUT / "summary_A.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"\n[evalA] wrote {OUT/'summary_A.md'} and {ep_csv}")


# ===========================================================================
# Diagnostics (no training): port validation, executed-vs-planned anomaly,
# control, Dijkstra edge-weight answer. Run BEFORE evalB / any text.
# ===========================================================================
def _follow_diag(polyline, cost_map, fields, seed=0, look_nm=3.0):
    """Exact copy of planners_compare.follow's loop, but also counts grounded (blocked) steps and
    returns the route length. Diagnostic only -- the real eval uses pc.follow unchanged."""
    import math
    import planners_compare as pc
    env = rx.MaritimeEnv(cost_map, seed=seed, fields=fields)
    env.reset()
    wp = []
    for p, q in zip(polyline[:-1], polyline[1:]):
        n = max(1, int(math.ceil(rx.haversine(p[0], p[1], q[0], q[1]) / 0.5)))
        wp += [(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) for t in np.arange(1, n + 1) / n]
    k, info, blocked = 0, {"arrived": False}, 0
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
        if info.get("grounded"):
            blocked += 1
        if term or trunc:
            break
    return list(env.trajectory) + [rx.GOAL], int(info.get("arrived", False)), blocked


def diag():
    from stable_baselines3 import PPO
    import planners_compare as pc
    provider, hours = make_provider()
    s_ij = rx.latlon_to_ij(*rx.START); g_ij = rx.latlon_to_ij(*rx.GOAL)

    print("=" * 62)
    print("(1) PORT VALIDATION -- paper's Normal map (exact main() recipe: ij_polyline, follow seed 7)")
    cost_n, fields_n = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
    poly_n = pc.ij_polyline(rx.dijkstra(cost_n, s_ij, g_ij))
    pl_n = rx.path_cost_nm(poly_n, cost_n)[0]
    tr7, a7 = pc.follow(poly_n, cost_n, fields_n, seed=7); ex7 = rx.path_cost_nm(tr7, cost_n)[0]
    tr0, a0 = pc.follow(poly_n, cost_n, fields_n, seed=0); ex0 = rx.path_cost_nm(tr0, cost_n)[0]
    print(f"    planned          {pl_n:.3f}   (expect 2.642)")
    print(f"    executed seed 7  {ex7:.3f}   (paper recipe, expect 2.440)   arrival {a7}")
    print(f"    executed seed 0  {ex0:.3f}   arrival {a0}   <- executed varies with follower start seed")

    print("=" * 62)
    print("(2) EXECUTED vs PLANNED -- June Protocol-A maps, follower seeds 0 and 7")
    deps = _june_departures(hours)
    for sd in (7, 0):
        exs, pls, blks, arrs = [], [], [], []
        for t_dep in deps:
            M, F = provider(t_dep)
            poly = pc.ij_polyline(rx.dijkstra(M, s_ij, g_ij))
            pls.append(rx.path_cost_nm(poly, M)[0])
            tr, a, b = _follow_diag(poly, M, F, seed=sd)
            exs.append(rx.path_cost_nm(tr, M)[0]); blks.append(b); arrs.append(a)
        exs, pls, blks, arrs = map(np.array, (exs, pls, blks, arrs))
        rel = (exs - pls) / pls * 100
        print(f"    [follower seed {sd}] executed>planned {(exs > pls).mean()*100:.0f}% of deps  "
              f"mean rel {rel.mean():+.1f}%  |  executed arrival {arrs.mean()*100:.0f}%  "
              f"blocked>0 {(blks > 0).mean()*100:.0f}% of routes (mean {blks.mean():.1f}/route)")

    print("=" * 62)
    print("(3) CONTROL -- PPO-static on its own training map (Jan-Mar mean), 10 seeds")
    mean_cost, mean_fields = mean_janmar_map(provider)
    pl_m = rx.path_cost_nm(rx.grid_path_latlons(rx.dijkstra(mean_cost, s_ij, g_ij)), mean_cost)[0]
    sm, sa = [], []
    for s in range(10):
        m = PPO.load(str(MODELS / f"ppo_static_seed{s}.zip"), device="cpu")
        res = rx.evaluate_ppo(m, mean_cost, 5, s, mean_fields)
        sm.append(np.mean([r["path_cost"] for r in res])); sa.append(np.mean([r["arrived"] for r in res]))
    sm = np.array(sm)
    print(f"    Dijkstra planned {pl_m:.3f}   PPO-static seed-mean median {np.median(sm):.3f}  arrival {100*np.mean(sa):.1f}%")
    print(f"    control gap vs planned: median {100 * (np.median(sm) / pl_m - 1):+.1f}%   (expect +3..+9%, Section 5.9)")

    print("=" * 62)
    print("(4) DIJKSTRA EDGE WEIGHTS -- run_experiments.dijkstra")
    print("    edge = step * (cost[dest] + 0.01),  step = 1.414 diag / 1.0 orth (neighbors_8)")
    print("    -> diagonal sqrt2 IS present, but in grid-step units, not nm: treats row (~1.2 nm)")
    print("       and col (~0.98 nm) moves as equal, and uses destination-cell cost; path_cost_nm")
    print("       scores cost x nm. So planned is near-optimal, not strictly optimal under the metric.")
    print("=" * 62)


# ===========================================================================
# Evaluation -- Protocol B (map updated every simulated hour during the voyage).
# The agent runs in the time-varying env (mode B); the Dijkstra references are the
# departure plan followed through the changing maps (frozen) and an hourly re-plan
# (replan). All sailing uses the paper's pure-pursuit decision and scoring.
# ===========================================================================
def _densify(poly):
    wp = []
    for p, q in zip(poly[:-1], poly[1:]):
        n = max(1, int(math.ceil(rx.haversine(p[0], p[1], q[0], q[1]) / 0.5)))
        wp += [(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) for t in np.arange(1, n + 1) / n]
    return wp or [rx.GOAL]


def _follow_action(env, wp, k, pc, look_nm=3.0):
    """One pure-pursuit decision (keep/port/starboard), identical to planners_compare.follow."""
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
    return best[0], k


class _Frozen:
    """Follow the departure-map Dijkstra plan, unchanged, through the time-varying maps."""
    def __init__(self, provider, t_dep, pc):
        self.pc = pc
        M0, _ = provider(t_dep)
        poly = pc.ij_polyline(rx.dijkstra(M0, rx.latlon_to_ij(*rx.START), rx.latlon_to_ij(*rx.GOAL)))
        self.wp = _densify(poly)
    def reset(self, env): self.k = 0
    def act(self, env):
        a, self.k = _follow_action(env, self.wp, self.k, self.pc); return a


class _Replan:
    """Re-plan from the current cell to the goal on the current (hourly) map, then follow."""
    def __init__(self, provider, t_dep, pc):
        self.pc = pc
    def reset(self, env): self.wp, self.k, self.last_hour = None, 0, None
    def act(self, env):
        hour = int(round(env.step_n * rx.DT_HOURS))
        if self.wp is None or hour != self.last_hour:
            self.last_hour = hour
            path = rx.dijkstra(env.cost_map, rx.latlon_to_ij(env.lat, env.lon), rx.latlon_to_ij(*rx.GOAL))
            # polyline from the ACTUAL re-planned cells (current -> goal); do NOT use ij_polyline,
            # which hard-codes rx.START as the first point and would put waypoints behind the vessel.
            poly = ([rx.ij_to_latlon(i, j) for (i, j) in path] + [rx.GOAL]) if path else [rx.GOAL]
            self.wp = _densify(poly); self.k = 0
        a, self.k = _follow_action(env, self.wp, self.k, self.pc); return a


def _complete(env, provider, t_dep, total, info):
    if not info.get("arrived"):
        hour = np.datetime64(t_dep, "h") + np.timedelta64(int(env.step_n * rx.DT_HOURS), "h")
        M, _ = provider(hour)
        total += rx.path_cost_nm([(env.lat, env.lon), rx.GOAL], M)[0]
    return total


def _run_policy_B(model, provider, t_dep, seed):
    env = TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode="B", seed=seed * 1000)
    obs, _ = env.reset(); done = False; total = 0.0; info = {"arrived": 0}
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(int(a)); total += info["cost"]; done = term or trunc
    return _complete(env, provider, t_dep, total, info), int(info.get("arrived", 0))


def _run_controller_B(controller, provider, t_dep):
    env = TimeVaryingEnv(provider, [t_dep], t_dep=t_dep, mode="B", seed=7)
    env.reset(); controller.reset(env); done = False; total = 0.0; info = {"arrived": 0}
    while not done:
        _, _, term, trunc, info = env.step(controller.act(env)); total += info["cost"]; done = term or trunc
    return _complete(env, provider, t_dep, total, info), int(info.get("arrived", 0))


def eval_protocolB():
    import csv
    import planners_compare as pc
    provider, hours = make_provider()
    deps = _june_departures(hours)
    print(f"[evalB] {len(deps)} June departures, map updated hourly during the voyage", flush=True)
    static, dist = _load_models()
    ep = OUT / "per_episode_B.csv"
    with open(ep, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["agent", "seed", "t_dep", "cost", "arrived", "frozen", "replan"])
        for di, t_dep in enumerate(deps):
            fr_c, _ = _run_controller_B(_Frozen(provider, t_dep, pc), provider, t_dep)
            rp_c, _ = _run_controller_B(_Replan(provider, t_dep, pc), provider, t_dep)
            for seed in range(10):
                for model, tag in ((static[seed], "static"), (dist[seed], "dist")):
                    c, a = _run_policy_B(model, provider, t_dep, seed)
                    w.writerow([tag, seed, str(t_dep), round(c, 6), a, round(fr_c, 6), round(rp_c, 6)])
            if (di + 1) % 20 == 0:
                print(f"  {di + 1}/{len(deps)} departures", flush=True)
    _summary_B(ep)


def _summary_B(ep_csv):
    import csv
    from scipy import stats
    rows = list(csv.DictReader(open(ep_csv, encoding="utf-8")))
    for r in rows:
        for k in ("cost", "frozen", "replan"):
            r[k] = float(r[k])
        r["seed"] = int(r["seed"]); r["arrived"] = int(r["arrived"])
    frozen = float(np.mean([r["frozen"] for r in rows]))
    replan = float(np.mean([r["replan"] for r in rows]))

    def seed_means(tag):
        return np.array([np.mean([r["cost"] for r in rows if r["agent"] == tag and r["seed"] == s]) for s in range(10)])

    def arr(tag):
        return 100.0 * np.mean([r["arrived"] for r in rows if r["agent"] == tag])

    out = ["# Section 5.10 -- Protocol B (map updated hourly during the voyage), paper's env/Dijkstra/follower", "",
           f"- Dijkstra frozen (mean) {frozen:.4f}   replan (mean) {replan:.4f}", ""]
    for tag in ("dist", "static"):
        sm = seed_means(tag); a = arr(tag)
        gf = 100.0 * (np.median(sm) / frozen - 1.0); gr = 100.0 * (np.median(sm) / replan - 1.0)
        wf = stats.wilcoxon(sm - frozen).pvalue if np.ptp(sm - frozen) > 0 else float("nan")
        wr = stats.wilcoxon(sm - replan).pvalue if np.ptp(sm - replan) > 0 else float("nan")
        out += [f"## PPO-{tag}",
                f"- seed-mean cost: median {np.median(sm):.4f}  mean {sm.mean():.4f}  SD {sm.std(ddof=1):.4f}  arrival {a:.1f}%",
                f"- gap vs frozen: median {gf:+.1f}%  (Wilcoxon p={wf:.3f})",
                f"- gap vs replan: median {gr:+.1f}%  (Wilcoxon p={wr:.3f})", ""]
    # within-voyage effect of re-planning (per departure, starts not involved here)
    per_dep = {}
    for r in rows:
        per_dep.setdefault(r["t_dep"], (r["frozen"], r["replan"]))
    diff = np.array([rp - fr for fr, rp in per_dep.values()])
    rel = 100.0 * diff / np.array([fr for fr, rp in per_dep.values()])
    wv = stats.wilcoxon(diff).pvalue if np.ptp(diff) > 0 else float("nan")
    out += ["## Within-voyage (replan - frozen), per departure",
            f"- mean {diff.mean():+.4f} ({rel.mean():+.2f}%)  median {np.median(diff):+.4f}  Wilcoxon p={wv:.3f}",
            f"- re-planning is {'' if abs(rel.mean()) >= 5 else 'practically negligible for '}this ~3.6 h transit", ""]
    mw = stats.mannwhitneyu(seed_means("static"), seed_means("dist")).pvalue
    out += [f"## PPO-static vs PPO-dist", f"- Mann-Whitney over seed means: p={mw:.4f}", ""]
    (OUT / "summary_B.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"\n[evalB] wrote {OUT/'summary_B.md'} and {ep_csv}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if mode == "validate":
        validate()
    elif mode == "smoke":
        smoke()
    elif mode == "train":
        train()
    elif mode == "diag":
        diag()
    elif mode == "eval":
        eval_protocolA()
    elif mode == "evalB":
        eval_protocolB()
    else:
        raise SystemExit(f"unknown stage {mode!r}")
