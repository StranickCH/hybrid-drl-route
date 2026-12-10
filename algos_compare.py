"""DRL algorithm comparison in environment v3: A2C, DQN, DDPG, TD3 and PPO / SAC with continuous actions,
next to PPO and SAC-Discrete (Section 5.9 of the paper reports PPO-cont, SAC-cont, DDPG and TD3).

Same scenarios, cost maps, observation (with weather),
reward, best-checkpoint selection (deterministic evaluation on start positions seed * 1000 + 777
every EVAL_EVERY steps) and final evaluation (N_EVAL_EPISODES episodes on seed * 1000, path cost in
cost.nm, route completed to the goal) as PPO in run_experiments.py.

  A2C   discrete actions (the 5 actions of PPO), 4 environments, 1 M steps (PPO budget), SB3 defaults
  DQN   discrete actions, 2e5 steps (SAC-Discrete budget), replay 2e5, batch 256, 10k warm-up,
        epsilon 1 -> 0.05 over the first 10% of the steps, one update every 4 steps
  DDPG  continuous actions, 2e5 steps, replay 2e5, batch 256, 10k warm-up, one update every 4 steps,
  TD3   Gaussian exploration noise 0.2
Continuous actions: a = (turn, speed) in [-1, 1]^2 -> course change a0 * 30 deg and speed change
a1 * 1 kn per 0.1-h step, i.e. the same limits as the discrete actions (30 deg, 1 kn), but any value
in between; the motion, grounding, reward and metric are those of MaritimeEnv.

  python algos_compare.py all          # every job in 4 processes, progress every minute, then summary
  python algos_compare.py summary
Scenarios: environment variable ALGO_SCENARIOS, e.g. "Normal;Storm" (default: all four).
Output: results\\algos_compare\\ (<scenario>\\<algo>_seed<k>.json, models, summary.md, algos_vs_ppo.csv,
fig_algos.png). Can be stopped and started again: finished seeds are reused.
"""
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as rx     # noqa: E402

OUT = Path(rx.RESULTS_DIR) / "algos_compare"
ALL_ALGOS = ["A2C", "DQN", "DDPG", "TD3", "PPO-cont", "SAC-cont"]
# ALGO_LIST selects the algorithms of a run (default: the first four); the summary shows every one found
ALGOS = [a for a in os.environ.get("ALGO_LIST", "A2C;DQN;DDPG;TD3").split(";") if a]
STEPS = {"A2C": rx.PPO_TIMESTEPS, "DQN": 200_000, "DDPG": 200_000, "TD3": 200_000,
         "PPO-cont": rx.PPO_TIMESTEPS, "SAC-cont": 200_000}
SB3_CLASS = {"A2C": "A2C", "DQN": "DQN", "DDPG": "DDPG", "TD3": "TD3", "PPO-cont": "PPO", "SAC-cont": "SAC"}
CONTINUOUS = ("DDPG", "TD3", "PPO-cont", "SAC-cont")
SCENARIOS = [s for s in os.environ.get("ALGO_SCENARIOS", ";".join(rx.SCENARIOS)).split(";") if s]
N_PROCS, THREADS, REPORT_EVERY = int(os.environ.get("DRL_PROCS", 4)), 2, 60      # DRL_PROCS: parallel processes


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ContinuousEnv(rx.MaritimeEnv):
    """MaritimeEnv with a continuous (turn, speed) action in [-1, 1]^2."""

    def __init__(self, cost_map, seed=None, fields=None):
        super().__init__(cost_map, seed=seed, fields=fields)
        from gymnasium import spaces
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
        self.cog = (self.cog + a[0] * rx.TURN_DEG) % 360
        self.sog = float(np.clip(self.sog + a[1] * 1.0, rx.V_MIN, rx.V_MAX))
        return super().step(0)                 # action 0 = keep the new course and speed


def env_class(algo):
    return ContinuousEnv if algo in CONTINUOUS else rx.MaritimeEnv


def result_file(scen, algo, seed):
    return OUT / scen.replace(" ", "_") / f"{algo}_seed{seed}.json"


def progress_file(scen, algo, seed):
    return result_file(scen, algo, seed).with_suffix(".progress")


def make_model(algo, cost_map, fields, seed, monitor):
    import stable_baselines3 as sb3
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    E = env_class(algo)
    if algo in ("A2C", "PPO-cont"):
        venv = VecMonitor(DummyVecEnv([(lambda r=r: E(cost_map, seed=seed + r, fields=fields)) for r in range(rx.N_ENVS)]),
                          filename=monitor)
        if algo == "A2C":
            return sb3.A2C("MlpPolicy", venv, gamma=0.99, seed=seed, device="cpu", verbose=0), rx.N_ENVS
        # same hyperparameters as the discrete PPO of run_experiments.train_ppo_seed
        return sb3.PPO("MlpPolicy", venv, learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=10, gamma=0.99,
                       clip_range=0.2, seed=seed, device="cpu", verbose=0), rx.N_ENVS
    env = Monitor(E(cost_map, seed=seed, fields=fields), filename=monitor)
    common = dict(buffer_size=200_000, batch_size=256, learning_starts=10_000, gamma=0.99,
                  train_freq=4, gradient_steps=1, seed=seed, device="cpu", verbose=0)
    if algo == "DQN":
        return sb3.DQN("MlpPolicy", env, learning_rate=3e-4, exploration_fraction=0.1,
                       exploration_final_eps=0.05, target_update_interval=2_000, **common), 1
    if algo == "SAC-cont":
        return sb3.SAC("MlpPolicy", env, learning_rate=3e-4, **common), 1
    from stable_baselines3.common.noise import NormalActionNoise
    noise = NormalActionNoise(np.zeros(2), 0.2 * np.ones(2))
    return getattr(sb3, algo)("MlpPolicy", env, action_noise=noise, **common), 1


def evaluate(model, algo, cost_map, fields, seed, n):
    env = env_class(algo)(cost_map, seed=seed * 1000, fields=fields)
    out = []
    for _ in range(n):
        obs, _ = env.reset(); done = False; info = {"arrived": False}; ret = 0.0
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a if algo in CONTINUOUS else int(a))
            ret += r; done = term or trunc
        c, nm = rx.path_cost_nm(list(env.trajectory) + [rx.GOAL], cost_map)
        out.append({"path_cost": c, "path_nm": nm, "arrived": int(info["arrived"]), "return": ret})
    return out


def run_job(scen, algo, seed):
    import torch
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
    from stable_baselines3.common.utils import set_random_seed
    torch.set_num_threads(THREADS)
    set_random_seed(seed)
    cost_map, fields = rx.build_cost_map(**rx.SCENARIOS[scen], return_fields=True)
    d = result_file(scen, algo, seed).parent; d.mkdir(parents=True, exist_ok=True)
    stem = d / f"{algo}_seed{seed}"
    model, n_envs = make_model(algo, cost_map, fields, seed, str(stem) + "_monitor")
    best_dir = d / f"{algo}_seed{seed}_best"
    pf = progress_file(scen, algo, seed)

    class Progress(BaseCallback):
        def _on_step(self):
            if self.n_calls % 2000 == 0:
                pf.write_text(str(self.num_timesteps))
            return True

    eval_cb = EvalCallback(env_class(algo)(cost_map, seed=seed * 1000 + 777, fields=fields),
                           n_eval_episodes=rx.N_EVAL_CKPT, eval_freq=max(1, rx.EVAL_EVERY // n_envs),
                           best_model_save_path=str(best_dir), log_path=str(best_dir), deterministic=True, verbose=0)
    t0 = time.time()
    model.learn(total_timesteps=STEPS[algo], callback=[eval_cb, Progress()], progress_bar=False)
    if (best_dir / "best_model.zip").exists():
        model = type(model).load(str(best_dir / "best_model.zip"), device="cpu")
    model.save(str(stem))
    ep = evaluate(model, algo, cost_map, fields, seed, rx.N_EVAL_EPISODES)
    json.dump({"scenario": scen, "algo": algo, "seed": seed, "steps": STEPS[algo],
               "train_min": (time.time() - t0) / 60, "episodes": ep}, open(result_file(scen, algo, seed), "w"))
    pf.unlink(missing_ok=True)
    print(f"{scen} {algo} seed {seed}: path cost {np.mean([e['path_cost'] for e in ep]):.3f}, "
          f"arrived {100 * np.mean([e['arrived'] for e in ep]):.0f}% [{(time.time() - t0) / 60:.0f} min]", flush=True)


def all_jobs():
    # longest jobs (A2C, 1 M steps) first in every process
    return [(s, a, k) for s in SCENARIOS for a in ALGOS for k in range(rx.N_SEEDS)]


def proc(idx):
    jobs = all_jobs()[idx::N_PROCS]
    for scen, algo, seed in jobs:
        if not result_file(scen, algo, seed).exists():
            run_job(scen, algo, seed)


def run_all():
    OUT.mkdir(parents=True, exist_ok=True)
    logs = Path(rx.ROOT) / "logs"; logs.mkdir(exist_ok=True)
    jobs = all_jobs()
    todo = [j for j in jobs if not result_file(*j).exists()]
    log(f"{len(jobs)} jobs ({', '.join(SCENARIOS)} x {', '.join(ALGOS)} x {rx.N_SEEDS} seeds), {len(todo)} to run, "
        f"{N_PROCS} processes")
    procs = []
    for p in range(N_PROCS):
        f = open(logs / f"algos_{p}.log", "w")
        procs.append((subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "proc", str(p)],
                                       stdout=f, stderr=subprocess.STDOUT), f))
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(REPORT_EVERY)
        done = sum(result_file(*j).exists() for j in jobs)
        running = []
        for j in jobs:
            pf = progress_file(*j)
            if pf.exists() and not result_file(*j).exists():
                try:
                    running.append(f"{j[1]} s{j[2]} {int(pf.read_text()) / STEPS[j[1]] * 100:3.0f}%")
                except ValueError:
                    pass
        el = (time.time() - t0) / 60
        print(f"--- {time.strftime('%H:%M')} ({el:.0f} min)  done {done}/{len(jobs)}  running: {'; '.join(running)}",
              flush=True)
    bad = [i for i, (p, f) in enumerate(procs) if p.wait() != 0]
    for _, f in procs:
        f.close()
    if bad:
        print(f"FAILED processes {bad}: see logs\\algos_<n>.log"); sys.exit(1)
    summary()


def per_seed(files):
    res = [json.load(open(f)) for f in files]
    cost = np.array([np.mean([e["path_cost"] for e in r["episodes"]]) for r in res])
    arr = 100 * np.mean([e["arrived"] for r in res for e in r["episodes"]])
    return cost, arr


def summary():
    from scipy import stats
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, L, figdata = [], ["# DRL algorithms in environment v3: path cost per seed (cost.nm)", "",
                            f"{rx.N_SEEDS} seeds x {rx.N_EVAL_EPISODES} episodes; unit = seed (mean over its episodes). "
                            "Mann-Whitney U against PPO and SAC-Discrete (independent seeds). IQM = mean of the middle 50% "
                            "of seeds. Steps: " + ", ".join(f"{a} {STEPS[a]:,}" for a in ALL_ALGOS) +
                            f"; PPO {rx.PPO_TIMESTEPS:,}; SAC-Discrete 200,000.", ""], {}
    for scen in SCENARIOS:
        sd = scen.replace(" ", "_")
        raw_f = Path(rx.EXP_DIR) / sd / "raw_results.json"
        if not raw_f.exists():
            L.append(f"{scen}: raw_results.json of PPO not found, skipped"); continue
        raw = json.load(open(raw_f))
        ppo = pd.DataFrame({"s": raw["ppo_seed"], "c": raw["ppo_path_costs"]}).groupby("s")["c"].mean().values
        dij = raw["baseline_path_costs"]["Dijkstra"]
        algos = {"PPO": (ppo, 100 * np.mean(raw["ppo_arrived"]))}
        sac_files = [Path(rx.ROOT) / "sac_results" / sd / f"seed{s}.json" for s in range(rx.N_SEEDS)]
        if all(f.exists() for f in sac_files):
            algos["SAC-Discrete"] = per_seed(sac_files)
        for a in ALL_ALGOS:
            fs = [result_file(scen, a, s) for s in range(rx.N_SEEDS)]
            have = [f for f in fs if f.exists()]
            if have:
                algos[a] = per_seed(have)
        figdata[scen] = ({k: v[0] for k, v in algos.items()}, dij)
        for name, (x, arr) in algos.items():
            h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            q = np.sort(x); k = len(q) // 4
            r = {"scenario": scen, "algorithm": name, "seeds": len(x), "mean": round(x.mean(), 3),
                 "95% CI": f"[{x.mean() - h:.3f}; {x.mean() + h:.3f}]", "median": round(float(np.median(x)), 3),
                 "IQM": round(float(q[k:len(q) - k].mean()), 3), "arrived, %": round(arr, 1),
                 "median vs Dijkstra, %": round(100 * (np.median(x) / dij - 1), 1),
                 "seeds within 25% of Dijkstra": int((x < 1.25 * dij).sum())}
            for ref in ("PPO", "SAC-Discrete"):
                if ref in algos and name != ref and len(x) > 1:
                    r[f"MW p vs {ref}"] = f"{stats.mannwhitneyu(x, algos[ref][0]).pvalue:.3g}"
            rows.append(r)
        rows.append({"scenario": scen, "algorithm": "Dijkstra", "mean": round(dij, 3)})
    if not rows:
        print("\n".join(L)); return
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "algos_vs_ppo.csv", index=False)
    for scen in T.scenario.unique():
        L += [f"## {scen}", "", "```", T[T.scenario == scen].drop(columns="scenario").fillna("").to_string(index=False),
              "```", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    fig, axs = plt.subplots(1, len(figdata), figsize=(4.2 * len(figdata), 3.6), squeeze=False)
    for ax, (scen, (algos, dij)) in zip(axs[0], figdata.items()):
        names = list(algos)
        ax.boxplot([algos[n] for n in names], widths=0.5)
        ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(names, rotation=30, fontsize=8)
        ax.axhline(dij, color="#333", ls="--", lw=1, label=f"Dijkstra ({dij:.2f})")
        ax.set_title(scen, fontsize=9); ax.legend(fontsize=7)
    axs[0][0].set_ylabel("Path cost per seed (cost.nm)")
    fig.tight_layout(); fig.savefig(OUT / "fig_algos.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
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
