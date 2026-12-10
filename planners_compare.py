"""Theta*, D* Lite and RRT* next to Dijkstra, A* and PPO under the common protocol of environment v3.
The paper uses the executed Dijkstra route of this script (Section 5.5).

Every planner plans on the same cost map (4 scenarios) with the edge cost of run_experiments.py
(step length x (cell cost + 0.01), land not passable). Each route is scored twice with the
path-integrated cost (cost.nm) of the paper:
  planned   the polyline of the planner itself;
  executed  the route sailed by the vessel model of the agent (MaritimeEnv: 30 deg turns per 6 min,
            12 kn, land blocks the move) with a waypoint follower (function follow below).
Also measured: planning time per route, the decision time of the trained PPO agents (v3), and the
value of incremental replanning: D* Lite repairs its plan after an obstruction appears on the route
ahead, Dijkstra plans again from scratch; times and costs are compared.
RRT* is random: 10 seeds per scenario, 4000 iterations.

  python planners_compare.py          # about 10-30 min
Output: results\\planners_compare\\ (planners.csv, replanning.csv, summary.md, fig_routes.png)
"""
import heapq
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_experiments as rx

OUT = Path(rx.RESULTS_DIR) / "planners_compare"
R, C = rx.GRID_ROWS, rx.GRID_COLS
NAV = rx.NAV if rx.NAV is not None else np.ones((R, C), bool)
MOVES = [(di, dj, 1.414 if di and dj else 1.0) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
RRT_SEEDS, RRT_ITERS = 10, 4000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def start_goal():
    return tuple(map(int, rx.latlon_to_ij(*rx.START))), tuple(map(int, rx.latlon_to_ij(*rx.GOAL)))


def ij_polyline(path_ij):
    """Grid path (cells or continuous (i, j)) -> lat/lon polyline START ... GOAL, as rx.grid_path_latlons."""
    pts = [rx.ij_to_latlon(i + 0.5, j + 0.5) for i, j in path_ij[1:-1]]
    return [rx.START] + pts + [rx.GOAL]


# ---------------------------------------------------------------- line cost on the grid
def seg_cells(a, b, ds=0.25):
    """Cells visited by the straight segment a -> b (cell coordinates) and its length in cell units."""
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(1, int(math.ceil(L / ds)))
    t = (np.arange(n) + 0.5) / n
    i = np.clip(np.floor(a[0] + t * (b[0] - a[0]) + 0.5).astype(int), 0, R - 1)
    j = np.clip(np.floor(a[1] + t * (b[1] - a[1]) + 0.5).astype(int), 0, C - 1)
    return i, j, L


def line_ok(a, b):
    i, j, _ = seg_cells(a, b)
    return bool(NAV[i, j].all())


def line_cost(cost, a, b):
    i, j, L = seg_cells(a, b)
    return L * float((cost[i, j] + 0.01).mean())


# ---------------------------------------------------------------- Theta*
def theta_star(cost, s, g):
    def h(n):
        return math.hypot(n[0] - g[0], n[1] - g[1]) * (float(cost[NAV].min()) + 0.01)
    gs, parent = {s: 0.0}, {s: s}
    heap, closed = [(h(s), s)], set()
    while heap:
        _, u = heapq.heappop(heap)
        if u in closed:
            continue
        if u == g:
            break
        closed.add(u)
        for di, dj, st in MOVES:
            v = (u[0] + di, u[1] + dj)
            if not (0 <= v[0] < R and 0 <= v[1] < C) or not NAV[v] or v in closed:
                continue
            p = parent[u]
            if line_ok(p, v):                                  # path 2: straight from the parent of u
                cand, par = gs[p] + line_cost(cost, p, v), p
            else:                                              # path 1: through u
                cand, par = gs[u] + st * (cost[v] + 0.01), u
            if cand < gs.get(v, math.inf):
                gs[v], parent[v] = cand, par
                heapq.heappush(heap, (cand + h(v), v))
    path, cur = [g], g
    while cur != s:
        cur = parent[cur]; path.append(cur)
    return path[::-1]


# ---------------------------------------------------------------- RRT*
def rrt_star(cost, s, g, seed, iters=RRT_ITERS, step=3.0, goal_bias=0.1):
    rng = np.random.default_rng(seed)
    free = np.argwhere(NAV)
    nodes = np.zeros((iters + 1, 2)); nodes[0] = s; n = 1
    par = [0]; cst = [0.0]
    best_goal, best_cost = None, math.inf
    gamma = 2.0 * math.sqrt(NAV.sum() / math.pi)
    for _ in range(iters):
        q = np.array(g, float) if rng.random() < goal_bias else free[rng.integers(len(free))] + rng.uniform(-0.5, 0.5, 2)
        d = np.hypot(*(nodes[:n] - q).T)
        n_near = int(np.argmin(d))
        a = nodes[n_near]
        new = q if d[n_near] <= step else a + (q - a) / d[n_near] * step
        if not line_ok(a, new):
            continue
        r = min(gamma * math.sqrt(math.log(n + 1) / (n + 1)), 2 * step)
        dn = np.hypot(*(nodes[:n] - new).T)
        near = np.flatnonzero(dn <= max(r, 1e-9))
        bp, bc = n_near, cst[n_near] + line_cost(cost, a, new)
        for m in near:                                         # best parent
            if m != n_near and cst[m] + dn[m] * 0.01 < bc and line_ok(nodes[m], new):
                c = cst[m] + line_cost(cost, nodes[m], new)
                if c < bc:
                    bp, bc = m, c
        nodes[n] = new; par.append(bp); cst.append(bc); ni = n; n += 1
        for m in near:                                         # rewire
            if m == bp:
                continue
            if bc + dn[m] * 0.01 < cst[m] and line_ok(new, nodes[m]):
                c = bc + line_cost(cost, new, nodes[m])
                if c < cst[m]:
                    par[m], cst[m] = ni, c
        dg = math.hypot(new[0] - g[0], new[1] - g[1])
        if dg <= step and line_ok(new, g):
            c = bc + line_cost(cost, new, g)
            if c < best_cost:
                best_goal, best_cost = ni, c
    if best_goal is None:
        return None
    path, cur = [tuple(g)], best_goal
    while cur != 0:
        path.append(tuple(nodes[cur])); cur = par[cur]
    path.append(tuple(s))
    return path[::-1]


# ---------------------------------------------------------------- D* Lite (Koenig and Likhachev, 2002)
class DStarLite:
    """Backward search from the goal; directed edge cost u -> v = step * (cost[v] + 0.01)."""

    def __init__(self, cost, s, g):
        self.c = cost.copy(); self.s, self.g = s, g; self.km = 0.0
        self.cmin = float(cost[NAV].min()) + 0.01
        self.gv = np.full((R, C), np.inf); self.rhs = np.full((R, C), np.inf)
        self.rhs[g] = 0.0; self.U = []; self.inq = {}
        self._push(g)

    def h(self, a, b):
        dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
        return (max(dx, dy) + 0.414 * min(dx, dy)) * self.cmin

    def key(self, u):
        m = min(self.gv[u], self.rhs[u])
        return (m + self.h(self.s, u) + self.km, m)

    def _push(self, u):
        k = self.key(u); self.inq[u] = k; heapq.heappush(self.U, (k, u))

    def nbrs(self, u):
        for di, dj, st in MOVES:
            v = (u[0] + di, u[1] + dj)
            if 0 <= v[0] < R and 0 <= v[1] < C and NAV[v]:
                yield v, st

    def update(self, u):
        if u != self.g:
            self.rhs[u] = min((st * (self.c[v] + 0.01) + self.gv[v] for v, st in self.nbrs(u)), default=np.inf)
        self.inq.pop(u, None)
        if self.gv[u] != self.rhs[u]:
            self._push(u)

    def compute(self):
        while self.U:
            k, u = self.U[0]
            if self.inq.get(u) != k:                       # stale entry
                heapq.heappop(self.U); continue
            if not (k < self.key(self.s) or self.rhs[self.s] != self.gv[self.s]):
                break
            heapq.heappop(self.U); del self.inq[u]
            knew = self.key(u)
            if k < knew:
                self._push(u)
            elif self.gv[u] > self.rhs[u]:
                self.gv[u] = self.rhs[u]
                for p, _ in self.nbrs(u):
                    self.update(p)
            else:
                self.gv[u] = np.inf
                self.update(u)
                for p, _ in self.nbrs(u):
                    self.update(p)

    def path(self, frm=None):
        u = frm or self.s; out = [u]
        for _ in range(R * C):
            if u == self.g:
                break
            u = min(self.nbrs(u), key=lambda vs: vs[1] * (self.c[vs[0]] + 0.01) + self.gv[vs[0]])[0]
            out.append(u)
        return out

    def change(self, new_start, cells, new_cost):
        """The vessel is at new_start; the cost of `cells` changes to new_cost."""
        self.km += self.h(self.s, new_start); self.s = new_start
        for v in cells:
            self.c[v] = new_cost
            for u, _ in self.nbrs(v):
                self.update(u)
            self.update(v)
        self.compute()


# ---------------------------------------------------------------- common executor
def nav_at(lat, lon):
    if not (rx.LAT_MIN <= lat <= rx.LAT_MAX and rx.LON_MIN <= lon <= rx.LON_MAX):
        return False
    return bool(NAV[rx.latlon_to_ij(lat, lon)])


def los(p, q, ds_nm=0.1):
    n = max(2, int(math.ceil(rx.haversine(p[0], p[1], q[0], q[1]) / ds_nm)))
    return all(nav_at(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) for t in np.linspace(0, 1, n))


def follow(polyline, cost_map, fields, seed, look_nm=3.0):
    """Sails a lat/lon polyline with the vessel model of the agent (pure pursuit): the target is the
    farthest waypoint ahead within look_nm that is visible over water; of the three headings (keep,
    30 deg to port, 30 deg to starboard) the one closest to the target is taken, unless it runs aground."""
    env = rx.MaritimeEnv(cost_map, seed=seed, fields=fields)
    env.reset()
    wp = []                                                             # polyline densified to 0.5 nm
    for p, q in zip(polyline[:-1], polyline[1:]):
        n = max(1, int(math.ceil(rx.haversine(p[0], p[1], q[0], q[1]) / 0.5)))
        wp += [(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) for t in np.arange(1, n + 1) / n]
    k, info = 0, {"arrived": False}
    for _ in range(rx.MAX_STEPS):
        here = (env.lat, env.lon)
        ahead = range(k, min(len(wp), k + 15))
        k = min(ahead, key=lambda i: rx.haversine(*here, *wp[i]))         # nearest waypoint ahead
        if rx.haversine(*here, *wp[k]) < 0.6 and k < len(wp) - 1:
            k += 1
        tgt = wp[k]
        for i in range(k, len(wp)):
            if rx.haversine(*here, *wp[i]) > look_nm:
                break
            if los(here, wp[i]):
                tgt = wp[i]
        want = rx.bearing(*here, *tgt)
        best = None
        for a, turn in ((0, 0.0), (1, -rx.TURN_DEG), (2, rx.TURN_DEG)):
            cog = (env.cog + turn) % 360
            d = env.sog * rx.DT_HOURS
            nl = env.lat + d * math.cos(math.radians(cog)) / 60.0
            no = env.lon + d * math.sin(math.radians(cog)) / (60.0 * math.cos(math.radians(env.lat)))
            err = abs((cog - want + 180) % 360 - 180) + (1000.0 if not nav_at(nl, no) else 0.0)
            if best is None or err < best[1]:
                best = (a, err)
        _, _, term, trunc, info = env.step(best[0])
        if term or trunc:
            break
    return list(env.trajectory) + [rx.GOAL], int(info.get("arrived", False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s, g = start_goal()
    rows, rep_rows, routes = [], [], {}
    for scen, params in rx.SCENARIOS.items():
        cost, fields = rx.build_cost_map(**params, return_fields=True)
        plans = {}
        t = time.perf_counter(); p = rx.dijkstra(cost, s, g); plans["Dijkstra"] = (p, time.perf_counter() - t)
        t = time.perf_counter(); p = rx.astar(cost, s, g); plans["A*"] = (p, time.perf_counter() - t)
        t = time.perf_counter(); p = theta_star(cost, s, g); plans["Theta*"] = (p, time.perf_counter() - t)
        t = time.perf_counter(); ds = DStarLite(cost, s, g); ds.compute(); p = ds.path(); plans["D* Lite"] = (p, time.perf_counter() - t)
        for k in range(RRT_SEEDS):
            t = time.perf_counter(); p = rrt_star(cost, s, g, seed=k); plans[f"RRT* s{k}"] = (p, time.perf_counter() - t)
        for name, (p, dt) in plans.items():
            if p is None:
                rows.append({"scenario": scen, "method": name.split(" s")[0], "seed": int(name.split(" s")[1]) if " s" in name else -1,
                             "found": 0, "plan_time_s": dt}); continue
            poly = ij_polyline(p)
            pc, nm = rx.path_cost_nm(poly, cost)
            traj, arr = follow(poly, cost, fields, seed=7)
            ec, enm = rx.path_cost_nm(traj, cost)
            rows.append({"scenario": scen, "method": name.split(" s")[0], "seed": int(name.split(" s")[1]) if " s" in name else -1,
                         "found": 1, "plan_time_s": dt, "planned_cost": pc, "planned_nm": nm, "vertices": len(poly),
                         "executed_cost": ec, "executed_nm": enm, "executed_arrived": arr})
            if scen == "Normal" and name in ("Dijkstra", "Theta*", "D* Lite", "RRT* s0"):
                routes[name] = poly
        log(f"{scen}: " + ", ".join(f"{r['method']} {r.get('planned_cost', float('nan')):.3f}" for r in rows if r["scenario"] == scen and r["seed"] <= 0))

        # incremental replanning: an obstruction (5 x 5 cells at cost 1.0) appears ahead on the route
        base = plans["Dijkstra"][0]
        for frac in (0.3, 0.5, 0.7):
            pos = base[int(len(base) * frac)]
            ahead = base[min(len(base) - 1, int(len(base) * frac) + 6)]
            cells = [(ahead[0] + a, ahead[1] + b) for a in range(-2, 3) for b in range(-2, 3)
                     if 0 <= ahead[0] + a < R and 0 <= ahead[1] + b < C and NAV[ahead[0] + a, ahead[1] + b]
                     and (ahead[0] + a, ahead[1] + b) != g]
            c2 = cost.copy()
            for v in cells:
                c2[v] = 1.0
            ds = DStarLite(cost, s, g); ds.compute()
            t = time.perf_counter(); ds.change(pos, cells, 1.0); pd_ = ds.path(); t_ds = time.perf_counter() - t
            t = time.perf_counter(); pdj = rx.dijkstra(c2, pos, g); t_dj = time.perf_counter() - t
            cd = rx.path_cost_nm(ij_polyline([pos] + pd_[1:]), c2)[0]
            cj = rx.path_cost_nm(ij_polyline([pos] + pdj[1:]), c2)[0]
            rep_rows.append({"scenario": scen, "obstruction_at": frac, "dstar_update_s": t_ds, "dijkstra_full_s": t_dj,
                             "dstar_cost": cd, "dijkstra_cost": cj})
    P = pd.DataFrame(rows); P.to_csv(OUT / "planners.csv", index=False)
    Rp = pd.DataFrame(rep_rows); Rp.to_csv(OUT / "replanning.csv", index=False)

    # PPO: results of the main experiment and the time of one decision
    ppo = []
    for scen in rx.SCENARIOS:
        f = Path(rx.EXP_DIR) / scen.replace(" ", "_") / "raw_results.json"
        if f.exists():
            raw = json.load(open(f))
            ppo.append({"scenario": scen, "method": "PPO (v3, 10 seeds x 30 episodes)",
                        "executed_cost_mean": float(np.mean(raw["ppo_path_costs"])),
                        "executed_cost_median": float(np.median(raw["ppo_path_costs"])),
                        "executed_arrived": float(np.mean(raw["ppo_arrived"]))})
    t_dec = None
    m0 = Path(rx.EXP_DIR) / "Normal" / "ppo_seed0.zip"
    if m0.exists():
        from stable_baselines3 import PPO
        cost, fields = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
        model = PPO.load(str(m0), device="cpu")
        env = rx.MaritimeEnv(cost, seed=0, fields=fields); obs, _ = env.reset()
        t = time.perf_counter()
        for _ in range(1000):
            model.predict(obs, deterministic=True)
        t_dec = (time.perf_counter() - t) / 1000
    summary(P, Rp, pd.DataFrame(ppo), t_dec)
    figure(routes)


def summary(P, Rp, Q, t_dec):
    L = ["# Theta*, D* Lite, RRT* vs Dijkstra and A* (environment v3, common protocol)", "",
         "planned = cost.nm of the planner's polyline; executed = cost.nm of the route sailed by the agent's vessel model "
         "with a waypoint follower (follow()). RRT*: mean over 10 seeds.", ""]
    f = P[P.found == 1]
    g = f.groupby(["scenario", "method"], sort=False).agg(planned=("planned_cost", "mean"), planned_nm=("planned_nm", "mean"),
                                                          executed=("executed_cost", "mean"), arrived=("executed_arrived", "mean"),
                                                          plan_time_s=("plan_time_s", "mean")).round(3)
    nf = P.groupby(["scenario", "method"], sort=False).found.agg(["sum", "count"])
    g["found"] = (nf["sum"].astype(str) + "/" + nf["count"].astype(str)).reindex(g.index)
    L += ["```", g.to_string(), "```", ""]
    if len(Q):
        L += ["PPO of the main experiment (executed by the agent itself):", "", "```", Q.round(3).to_string(index=False), "```", ""]
    if t_dec is not None:
        L += [f"PPO decision time: {1000 * t_dec:.2f} ms per step (CPU, one process).", ""]
    L += ["## Incremental replanning after an obstruction on the route ahead", "",
          "```", Rp.round(4).to_string(index=False), "```", "",
          f"Mean time: D* Lite update {1000 * Rp.dstar_update_s.mean():.1f} ms, Dijkstra from scratch {1000 * Rp.dijkstra_full_s.mean():.1f} ms; "
          f"largest cost difference {float((Rp.dstar_cost - Rp.dijkstra_cost).abs().max()):.4f}.", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary: {OUT / 'summary.md'}")


def figure(routes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cost = rx.build_cost_map(**rx.SCENARIOS["Normal"])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(cost, origin="lower", extent=[rx.LON_MIN, rx.LON_MAX, rx.LAT_MIN, rx.LAT_MAX], cmap="RdYlGn_r", aspect="auto")
    for (name, poly), c in zip(routes.items(), ["tab:blue", "tab:purple", "k", "tab:orange"]):
        la, lo = zip(*poly)
        ax.plot(lo, la, color=c, lw=1.6, label=name)
    ax.legend(); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_title("Planned routes, Normal scenario")
    fig.savefig(OUT / "fig_routes.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
