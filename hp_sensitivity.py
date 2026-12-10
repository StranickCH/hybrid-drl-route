"""Hyperparameter sensitivity of PPO and TD3, environment v3, Normal map, fixed route (Section 5.9 of the paper).

The main experiment used one setting per algorithm (PPO: run_experiments.train_ppo_seed; TD3: the
Stable-Baselines3 defaults of algos_compare.py). Here one setting is changed at a time, 5 seeds each
(seeds 0-4; the reference runs are the existing seeds 0-4 of the main experiment / algos_compare):
  PPO  (discrete, 1 M steps): learning rate 1e-4 / 1e-3 (ref 3e-4); rollout n_steps 128 / 2048 (ref 512);
       network 256 x 256 (ref 64 x 64); entropy coefficient 0.01 (ref 0)
  TD3  (continuous, 2e5 steps): learning rate 1e-4 / 3e-3 (ref 1e-3); exploration noise 0.1 / 0.4 (ref 0.2);
       network 64 x 64 (ref 400 x 300)
Same checkpoint selection and evaluation (30 episodes, path cost on the Normal map) as the main runs.

  python hp_sensitivity.py all      # 55 runs in DRL_PROCS processes (default 4), about 3-4 h with 7
  python hp_sensitivity.py summary
Output: results\\hp_sensitivity\\ (<algo>_<setting>_seed<k>.json, models, summary.md)
"""
import json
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
import algos_compare as ac           # noqa: E402
import run_experiments as rx         # noqa: E402

OUT = Path(rx.RESULTS_DIR) / "hp_sensitivity"
SEEDS = list(range(5))
SETTINGS = {
    "PPO": {"lr1e-4": {"learning_rate": 1e-4}, "lr1e-3": {"learning_rate": 1e-3},
            "nsteps128": {"n_steps": 128}, "nsteps2048": {"n_steps": 2048},
            "net256": {"policy_kwargs": {"net_arch": [256, 256]}}, "ent0.01": {"ent_coef": 0.01}},
    "TD3": {"lr1e-4": {"learning_rate": 1e-4}, "lr3e-3": {"learning_rate": 3e-3},
            "noise0.1": {"noise": 0.1}, "noise0.4": {"noise": 0.4}, "net64": {"policy_kwargs": {"net_arch": [64, 64]}}},
}
N_PROCS, THREADS = int(os.environ.get("DRL_PROCS", 4)), 2


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jobs():
    return [(a, k, s) for s in SEEDS for a in SETTINGS for k in SETTINGS[a]]


def result_file(a, k, s):
    return OUT / f"{a}_{k}_seed{s}.json"


def run_job(algo, key, seed):
    import torch
    import stable_baselines3 as sb3
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    torch.set_num_threads(THREADS)
    set_random_seed(seed)
    cost, fields = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
    over = dict(SETTINGS[algo][key])
    stem = OUT / f"{algo}_{key}_seed{seed}"
    t0 = time.time()
    if algo == "PPO":
        venv = VecMonitor(DummyVecEnv([(lambda r=r: rx.MaritimeEnv(cost, seed=seed + r, fields=fields)) for r in range(rx.N_ENVS)]),
                          filename=str(stem) + "_monitor")
        kw = dict(learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=10, gamma=0.99, clip_range=0.2)
        kw.update(over)
        model = sb3.PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **kw)
        n_envs, steps, E = rx.N_ENVS, rx.PPO_TIMESTEPS, rx.MaritimeEnv
    else:
        env = Monitor(ac.ContinuousEnv(cost, seed=seed, fields=fields), filename=str(stem) + "_monitor")
        sigma = over.pop("noise", 0.2)
        model = sb3.TD3("MlpPolicy", env, action_noise=NormalActionNoise(np.zeros(2), sigma * np.ones(2)),
                        buffer_size=200_000, batch_size=256, learning_starts=10_000, gamma=0.99, train_freq=4,
                        gradient_steps=1, seed=seed, device="cpu", verbose=0, **over)
        n_envs, steps, E = 1, ac.STEPS["TD3"], ac.ContinuousEnv
    best = OUT / f"{algo}_{key}_seed{seed}_best"
    cb = EvalCallback(E(cost, seed=seed * 1000 + 777, fields=fields), n_eval_episodes=rx.N_EVAL_CKPT,
                      eval_freq=max(1, rx.EVAL_EVERY // n_envs), best_model_save_path=str(best), log_path=str(best),
                      deterministic=True, verbose=0)
    model.learn(total_timesteps=steps, callback=cb, progress_bar=False)
    if (best / "best_model.zip").exists():
        model = type(model).load(str(best / "best_model.zip"), device="cpu")
    model.save(str(stem))
    ep = ac.evaluate(model, algo, cost, fields, seed, rx.N_EVAL_EPISODES)
    json.dump({"algo": algo, "setting": key, "seed": seed, "train_min": (time.time() - t0) / 60, "episodes": ep},
              open(result_file(algo, key, seed), "w"))
    print(f"{algo} {key} seed {seed}: path cost {np.mean([e['path_cost'] for e in ep]):.3f} [{(time.time() - t0) / 60:.0f} min]", flush=True)


def proc(idx):
    for j in jobs()[idx::N_PROCS]:
        if not result_file(*j).exists():
            run_job(*j)


def run_all():
    OUT.mkdir(parents=True, exist_ok=True)
    logs = Path(rx.ROOT) / "logs"; logs.mkdir(exist_ok=True)
    J = jobs()
    log(f"{len(J)} runs, {sum(not result_file(*j).exists() for j in J)} to do, {N_PROCS} processes")
    procs = []
    for p in range(N_PROCS):
        f = open(logs / f"hp_{p}.log", "w")
        procs.append((subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "proc", str(p)],
                                       stdout=f, stderr=subprocess.STDOUT), f))
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(60)
        done = sum(result_file(*j).exists() for j in J)
        print(f"--- {time.strftime('%H:%M')} ({(time.time() - t0) / 60:.0f} min)  done {done}/{len(J)}", flush=True)
    bad = [i for i, (p, _) in enumerate(procs) if p.wait() != 0]
    for _, f in procs:
        f.close()
    if bad:
        raise SystemExit("training failed, see logs\\hp_*.log")
    summary()


def per_seed(f):
    d = json.load(open(f))
    return np.mean([e["path_cost"] for e in d["episodes"]]), np.mean([e["arrived"] for e in d["episodes"]])


def summary():
    from scipy import stats
    dij = rx.path_cost_nm(rx.grid_path_latlons(rx.dijkstra(rx.build_cost_map(**rx.SCENARIOS["Normal"]),
                                                           rx.latlon_to_ij(*rx.START), rx.latlon_to_ij(*rx.GOAL))),
                          rx.build_cost_map(**rx.SCENARIOS["Normal"]))[0]
    raw = json.load(open(Path(rx.EXP_DIR) / "Normal" / "raw_results.json"))
    pp = pd.DataFrame({"s": raw["ppo_seed"], "c": raw["ppo_path_costs"], "a": raw["ppo_arrived"]})
    ref = {"PPO": (pp[pp.s.isin(SEEDS)].groupby("s").c.mean().values, 100 * pp[pp.s.isin(SEEDS)].a.mean())}
    td = [per_seed(ac.result_file("Normal", "TD3", s)) for s in SEEDS if ac.result_file("Normal", "TD3", s).exists()]
    ref["TD3"] = (np.array([x for x, _ in td]), 100 * np.mean([y for _, y in td])) if td else (np.array([]), np.nan)
    rows = []
    for algo, settings in SETTINGS.items():
        x0, a0 = ref[algo]
        rows.append({"algo": algo, "setting": "reference", "seeds": len(x0), "mean": round(x0.mean(), 3) if len(x0) else np.nan,
                     "median": round(float(np.median(x0)), 3) if len(x0) else np.nan,
                     "median vs Dijkstra, %": round(100 * (np.median(x0) / dij - 1), 1) if len(x0) else np.nan, "arrived, %": round(a0, 1)})
        for k in settings:
            fs = [result_file(algo, k, s) for s in SEEDS if result_file(algo, k, s).exists()]
            if not fs:
                continue
            v = [per_seed(f) for f in fs]
            x = np.array([c for c, _ in v])
            r = {"algo": algo, "setting": k, "seeds": len(x), "mean": round(x.mean(), 3), "median": round(float(np.median(x)), 3),
                 "median vs Dijkstra, %": round(100 * (np.median(x) / dij - 1), 1), "arrived, %": round(100 * np.mean([a for _, a in v]), 1)}
            if len(x) > 1 and len(x0) > 1:
                r["MW p vs reference"] = f"{stats.mannwhitneyu(x, x0).pvalue:.3g}"
            rows.append(r)
    L = ["# Hyperparameter sensitivity (environment v3, Normal map, fixed route)", "",
         f"Path cost per seed (mean over {rx.N_EVAL_EPISODES} episodes); {len(SEEDS)} seeds per setting; reference = the "
         f"setting of the main comparison, seeds {SEEDS[0]}-{SEEDS[-1]}. Planned Dijkstra = {dij:.3f}. Mann-Whitney U against "
         "the reference.", "", "```", pd.DataFrame(rows).fillna("").to_string(index=False), "```", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary: {OUT / 'summary.md'}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    OUT.mkdir(parents=True, exist_ok=True)
    if mode == "all":
        run_all()
    elif mode == "proc":
        proc(int(sys.argv[2]))
    elif mode == "summary":
        summary()
    else:
        raise SystemExit(__doc__)
