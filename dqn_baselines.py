"""Value-based baselines from earlier ship-routing studies, with the training budget of PPO (environment v3).

The DQN of algos_compare.py was trained for 2e5 steps (the SAC-Discrete budget) and did not converge in
every seed. Earlier DRL routing studies use DQN (e.g. Gao et al. 2023, Guo et al. 2021) and Double DQN
(Latinopoulos et al. 2025), so both are trained here for 1e6 steps, the budget of PPO:

  DQN-1M    Stable-Baselines3 DQN, the settings of algos_compare.py (replay 2e5, batch 256, 10k warm-up,
            epsilon 1 -> 0.05 over the first 10% of the steps, one update every 4 steps, target update
            every 2,000 steps), 1e6 steps
  DDQN-1M   the same, with the Double DQN target (van Hasselt et al. 2016): the online network chooses the
            next action and the target network evaluates it

Everything else (scenarios, cost maps, observation, discrete actions, reward, best-checkpoint selection,
final evaluation of 30 episodes, 10 seeds) is that of algos_compare.py / run_experiments.py.

  python dqn_baselines.py all        # every job in DRL_PROCS processes (default 6), then the summary
  python dqn_baselines.py summary
Output: results\\algos_compare\\<scenario>\\DQN-1M_seed<k>.json, DDQN-1M_seed<k>.json and the summary of
algos_compare (summary.md, algos_vs_ppo.csv). Finished seeds are reused, so the run can be restarted.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("DRL_PROCS", "6")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import algos_compare as ac          # noqa: E402

NEW = ["DQN-1M", "DDQN-1M"]
ac.STEPS.update({a: 1_000_000 for a in NEW})
ac.ALL_ALGOS = ac.ALL_ALGOS + [a for a in NEW if a not in ac.ALL_ALGOS]
ac.ALGOS = NEW
_base_make_model = ac.make_model


def double_dqn_class():
    import torch as th
    import torch.nn.functional as F
    from stable_baselines3 import DQN

    class DoubleDQN(DQN):
        """DQN with the Double DQN target; otherwise identical to stable_baselines3.DQN.train()."""

        def train(self, gradient_steps, batch_size=100):
            self.policy.set_training_mode(True)
            self._update_learning_rate(self.policy.optimizer)
            losses = []
            for _ in range(gradient_steps):
                data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
                disc = getattr(data, "discounts", None)
                disc = self.gamma if disc is None else disc
                with th.no_grad():
                    next_a = self.q_net(data.next_observations).argmax(dim=1, keepdim=True)
                    next_q = th.gather(self.q_net_target(data.next_observations), dim=1, index=next_a)
                    target = data.rewards + (1 - data.dones) * disc * next_q
                current = th.gather(self.q_net(data.observations), dim=1, index=data.actions.long())
                loss = F.smooth_l1_loss(current, target)
                losses.append(loss.item())
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += gradient_steps
            self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
            self.logger.record("train/loss", sum(losses) / len(losses))

    return DoubleDQN


def make_model(algo, cost_map, fields, seed, monitor):
    if algo not in NEW:
        return _base_make_model(algo, cost_map, fields, seed, monitor)
    from stable_baselines3 import DQN
    from stable_baselines3.common.monitor import Monitor
    env = Monitor(ac.rx.MaritimeEnv(cost_map, seed=seed, fields=fields), filename=monitor)
    cls = double_dqn_class() if algo == "DDQN-1M" else DQN
    return cls("MlpPolicy", env, learning_rate=3e-4, buffer_size=200_000, batch_size=256, learning_starts=10_000,
               gamma=0.99, train_freq=4, gradient_steps=1, exploration_fraction=0.1, exploration_final_eps=0.05,
               target_update_interval=2_000, seed=seed, device="cpu", verbose=0), 1


ac.make_model = make_model


def run_all():
    ac.OUT.mkdir(parents=True, exist_ok=True)
    logs = Path(ac.rx.ROOT) / "logs"; logs.mkdir(exist_ok=True)
    jobs = ac.all_jobs()
    todo = [j for j in jobs if not ac.result_file(*j).exists()]
    ac.log(f"{len(jobs)} jobs ({', '.join(NEW)} x {len(ac.SCENARIOS)} scenarios x {ac.rx.N_SEEDS} seeds), "
           f"{len(todo)} to run, {ac.N_PROCS} processes")
    procs = []
    for p in range(ac.N_PROCS):
        f = open(logs / f"dqn_{p}.log", "w")
        procs.append((subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "proc", str(p)],
                                       stdout=f, stderr=subprocess.STDOUT), f))
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(ac.REPORT_EVERY)
        done = sum(ac.result_file(*j).exists() for j in jobs)
        running = []
        for j in jobs:
            pf = ac.progress_file(*j)
            if pf.exists() and not ac.result_file(*j).exists():
                try:
                    running.append(f"{j[0][:6]} {j[1]} s{j[2]} {int(pf.read_text()) / ac.STEPS[j[1]] * 100:3.0f}%")
                except ValueError:
                    pass
        print(f"--- {time.strftime('%H:%M')} ({(time.time() - t0) / 60:.0f} min)  done {done}/{len(jobs)}  "
              f"running: {'; '.join(running)}", flush=True)
    bad = [i for i, (p, f) in enumerate(procs) if p.wait() != 0]
    for _, f in procs:
        f.close()
    if bad:
        print(f"FAILED processes {bad}: see logs\\dqn_<n>.log"); sys.exit(1)
    ac.summary()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "all":
        run_all()
    elif mode == "proc":
        ac.proc(int(sys.argv[2]))
    elif mode == "summary":
        ac.summary()
    elif mode == "test":                      # a few thousand steps of each new algorithm, to check the setup
        for a in NEW:
            ac.STEPS[a] = 12_000
        ac.OUT = ac.OUT.parent / "algos_compare_test"
        ac.run_job("Normal", "DDQN-1M", 0); ac.run_job("Normal", "DQN-1M", 0)
    else:
        raise SystemExit(__doc__)
