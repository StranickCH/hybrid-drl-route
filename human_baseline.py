"""Real transits from AIS as a reference ("how ships actually sail"; Section 5.5 of the paper).

Transits between the Port of Houston (START) and Galveston (GOAL) are taken from the AIS data of
January-June 2024 (cargo vessels and tankers, AIS types 70-89): the track from the last report
within 3 nm of one end to the first report within 3 nm of the other end, at most 12 h later
(two consecutive days are read together, so passages over midnight are kept). Inbound transits
are reversed, since the cost map has no direction. Each transit is scored like the methods of
the paper:
  - path-integrated cost on the Normal map of environment v3 (cost.nm), length, duration;
  - the ratio to the Dijkstra route between the same two end cells (the fair comparison: the
    real track does not start and end exactly at START and GOAL);
  - the full route START -> track -> GOAL (straight connectors) for the comparison with PPO;
  - safety against the other moving vessels of the same day (AIS types 70-89, SOG >= 1 kn, own
    vessel excluded), sampled every 6 min: minimum distance, steps closer than
    0.25 nm, closer than 0.05 nm.
For comparison the same map gives Dijkstra (planned and executed by the vessel model) and the
PPO agents of the main experiment (raw_results.json).

  python human_baseline.py          # a few minutes
Output: results\\human_baseline\\ (transits.csv, summary.md, fig_transits.png)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as rx         # noqa: E402
import planners_compare as pcmp      # noqa: E402

OUT = Path(rx.RESULTS_DIR) / "human_baseline"
END_NM, MAX_H, DT_H = 3.0, 12.0, 0.1
MAX_JUMP_NM, MAX_LEN_NM = 3.0, 70.0        # quality filter of the AIS tracks
SAFE_NM, COLL_NM = 0.25, 0.05
COLS = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "VesselType", "VesselName"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dist_nm(lat, lon, p):
    return rx.haversine(lat, lon, p[0], p[1])


def transits_of(day_df):
    """(mmsi, name, direction, track DataFrame) for every complete transit in one day's data."""
    out = []
    for mmsi, g in day_df.groupby("MMSI"):
        g = g.sort_values("t")
        ds, dg = dist_nm(g.LAT.values, g.LON.values, rx.START), dist_nm(g.LAT.values, g.LON.values, rx.GOAL)
        for a_d, b_d, direction in ((ds, dg, "outbound"), (dg, ds, "inbound")):
            i = 0
            while i < len(g):
                if a_d[i] > END_NM:
                    i += 1; continue
                j = i
                while j + 1 < len(g) and a_d[j + 1] <= END_NM:      # last report near the departure end
                    j += 1
                k = j + 1
                while k < len(g) and b_d[k] > END_NM and (g.t.iloc[k] - g.t.iloc[j]) <= MAX_H:
                    k += 1
                if k < len(g) and b_d[k] <= END_NM and (g.t.iloc[k] - g.t.iloc[j]) <= MAX_H:
                    out.append((mmsi, str(g.VesselName.iloc[0]), direction, g.iloc[j:k + 1]))
                    i = k + 1
                else:
                    i = j + 1
    return out


def traffic_positions(day_df, times):
    """Interpolated positions of the moving vessels at the given hours: dict mmsi -> (lat, lon)."""
    pos = {}
    for mmsi, g in day_df[day_df.SOG >= 1.0].groupby("MMSI"):
        g = g.sort_values("t")
        if len(g) < 2:
            continue
        la = np.interp(times, g.t.values, g.LAT.values, left=np.nan, right=np.nan)
        lo = np.interp(times, g.t.values, g.LON.values, left=np.nan, right=np.nan)
        near = np.array([np.min(np.abs(g.t.values - x)) for x in times]) <= 0.25
        la[~near] = lo[~near] = np.nan
        pos[mmsi] = (la, lo)
    return pos


def read_day(f):
    d = pd.read_parquet(f, columns=COLS)
    d = d[d.VesselType.between(70, 89) & np.isfinite(d.LAT) & np.isfinite(d.LON)].copy()
    t = pd.to_datetime(d.BaseDateTime, utc=True)
    d["t"] = (t - t.dt.normalize()).dt.total_seconds() / 3600.0
    return d


def main():
    OUT.mkdir(exist_ok=True)
    cost = rx.build_cost_map(**rx.SCENARIOS["Normal"])
    files = sorted(Path(rx.AIS_MERGED).glob("*_era5.parquet"))
    log(f"{len(files)} days of AIS data")
    rows, tracks, skipped = [], [], 0
    nxt = read_day(files[0]) if files else None
    for n, f in enumerate(files, 1):
        d = nxt
        if n < len(files):
            nxt = read_day(files[n])
            nb = nxt.copy(); nb["t"] = nb.t + 24.0
            d2 = pd.concat([d, nb], ignore_index=True)       # day n + day n+1 (hours 24-48)
        else:
            d2 = d
        for mmsi, name, direction, tr in transits_of(d2):
            if tr.t.iloc[0] >= 24.0:                          # starts on the next day: counted there
                continue
            la, lo = tr.LAT.values, tr.LON.values
            jumps = rx.haversine(la[:-1], lo[:-1], la[1:], lo[1:])
            if len(la) < 10 or jumps.max() > MAX_JUMP_NM or jumps.sum() > MAX_LEN_NM:
                skipped += 1                                  # AIS position jumps or a broken track
                continue
            core = list(zip(la, lo))
            if direction == "inbound":
                core = core[::-1]
            poly = [rx.START] + core + [rx.GOAL]
            pc, nm = rx.path_cost_nm(poly, cost)
            cc, cnm = rx.path_cost_nm(core, cost)
            a, b = rx.latlon_to_ij(*core[0]), rx.latlon_to_ij(*core[-1])
            dij = rx.dijkstra(cost, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])))
            dpc = rx.path_cost_nm([core[0]] + pcmp.ij_polyline(dij)[1:-1] + [core[-1]], cost)[0] if dij else np.nan
            grid = np.arange(tr.t.iloc[0], tr.t.iloc[-1] + 1e-9, DT_H)
            own_la, own_lo = np.interp(grid, tr.t.values, la), np.interp(grid, tr.t.values, lo)
            others = traffic_positions(d2[(d2.MMSI != mmsi) & d2.LAT.between(rx.LAT_MIN, rx.LAT_MAX)
                                          & d2.LON.between(rx.LON_MIN, rx.LON_MAX)], grid)
            dmin = np.full(len(grid), np.inf)
            for ola, olo in others.values():
                dd = rx.haversine(own_la, own_lo, ola, olo)
                dmin = np.fmin(dmin, np.where(np.isfinite(dd), dd, np.inf))
            rows.append({"date": f.name[4:14], "mmsi": mmsi, "vessel": name, "direction": direction,
                         "path_cost": pc, "length_nm": nm, "core_cost": cc, "core_nm": cnm,
                         "dijkstra_same_ends": dpc, "ratio_to_dijkstra": cc / dpc if dpc and np.isfinite(dpc) else np.nan,
                         "duration_h": tr.t.iloc[-1] - tr.t.iloc[0],
                         "mean_sog_kn": float(tr.SOG.mean()), "min_dist_nm": float(np.min(dmin)),
                         "near_steps": int((dmin < SAFE_NM).sum()), "close_steps": int((dmin < COLL_NM).sum()),
                         "steps": len(grid)})
            tracks.append(poly)
        if n % 20 == 0 or n == len(files):
            log(f"  {n}/{len(files)} days, {len(rows)} transits so far")
    T = pd.DataFrame(rows); T.to_csv(OUT / "transits.csv", index=False)

    s, g = pcmp.start_goal()
    dpoly = pcmp.ij_polyline(rx.dijkstra(cost, s, g))
    _, fields = rx.build_cost_map(**rx.SCENARIOS["Normal"], return_fields=True)
    dex = rx.path_cost_nm(pcmp.follow(dpoly, cost, fields, seed=7)[0], cost)[0]
    ref = {"Dijkstra, planned": rx.path_cost_nm(dpoly, cost)[0], "Dijkstra, executed by the vessel model": dex}
    f = Path(rx.EXP_DIR) / "Normal" / "raw_results.json"
    if f.exists():
        raw = json.load(open(f))
        ref["PPO (v3), median of 10 seeds x 30 episodes"] = float(np.median(raw["ppo_path_costs"]))
    L = ["# Real transits Port of Houston - Galveston (AIS, January-June 2024) on the cost map of v3", "",
         f"Ends: last report within {END_NM} nm of one end, first report within {END_NM} nm of the other, "
         f"at most {MAX_H:.0f} h; AIS types 70-89. Excluded as broken tracks (a jump > {MAX_JUMP_NM} nm between "
         f"reports, length > {MAX_LEN_NM} nm or < 10 reports): {skipped}.", ""]
    if len(T):
        L += [f"{len(T)} transits of {T.mmsi.nunique()} vessels ({(T.direction == 'outbound').sum()} outbound, "
              f"{(T.direction == 'inbound').sum()} inbound, reversed).", ""]
        q = T[["path_cost", "length_nm", "core_cost", "ratio_to_dijkstra", "duration_h", "mean_sog_kn",
               "min_dist_nm", "near_steps", "close_steps"]].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).T.round(3)
        L += ["```", q.to_string(), "```", ""]
        r = T.ratio_to_dijkstra.dropna()
        if len(r) > 1:
            from scipy import stats
            m, se = r.mean(), r.std(ddof=1) / np.sqrt(len(r))
            ci = stats.t.ppf(0.975, len(r) - 1) * se
            rng = np.random.default_rng(0)
            bm = np.median(rng.choice(r.values, (2000, len(r))), axis=1)
            L += [f"Real track / Dijkstra between the same end cells: median {r.median():.3f} "
                  f"(bootstrap 95% CI {np.percentile(bm, 2.5):.3f}-{np.percentile(bm, 97.5):.3f}), mean {m:.3f} "
                  f"(95% CI {m - ci:.3f}-{m + ci:.3f}); tracks cheaper than Dijkstra: {100 * (r < 1).mean():.1f}%.", ""]
        L += ["Full route START -> real track -> GOAL against the methods of the paper (cost.nm):", ""]
        for k, v in ref.items():
            L.append(f"- {k}: {v:.3f}; real transits more expensive: {100 * (T.path_cost > v).mean():.0f}%; "
                     f"median real / method = {T.path_cost.median() / v:.3f}")
        L += ["", f"Transits with at least one 6-min step closer than {SAFE_NM} nm to another moving vessel: "
              f"{100 * (T.near_steps > 0).mean():.1f}%; closer than {COLL_NM} nm: {100 * (T.close_steps > 0).mean():.1f}%; "
              f"median minimum distance {T.min_dist_nm.median():.3f} nm.",
              "Real passages are (as far as is known) without collisions, so these figures show how the "
              "common 0.25-nm near-miss threshold relates to practice in the channel. AIS positions have errors of tens of "
              "metres and gaps of minutes, so the smallest distances are approximate.", ""]
        by = T.groupby("direction")[["path_cost", "ratio_to_dijkstra", "duration_h", "min_dist_nm"]].median().round(3)
        L += ["Medians by direction:", "```", by.to_string(), "```", ""]
        L += [f"Share of transits closer than d to another moving vessel at least once: " + ", ".join(
            f"{x} nm {100 * (T.min_dist_nm < x).mean():.0f}%" for x in (0.05, 0.1, 0.15, 0.25, 0.35, 0.5)), ""]
        mon = T.assign(month=T.date.str[5:7]).groupby("month").agg(n=("path_cost", "size"), path_cost=("path_cost", "median"),
                                                                   near_share=("near_steps", lambda x: (x > 0).mean()))
        L += ["By month:", "```", mon.round(3).to_string(), "```", ""]
    else:
        L += ["No complete transits found."]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    figure(cost, tracks, dpoly)
    log(f"summary: {OUT / 'summary.md'}")


def figure(cost, tracks, dpoly):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(cost, origin="lower", extent=[rx.LON_MIN, rx.LON_MAX, rx.LAT_MIN, rx.LAT_MAX], cmap="RdYlGn_r", aspect="auto")
    for p in tracks[:300]:
        la, lo = zip(*p)
        ax.plot(lo, la, color="k", lw=0.4, alpha=0.25)
    la, lo = zip(*dpoly)
    ax.plot(lo, la, color="tab:blue", lw=2, label="Dijkstra")
    ax.plot([], [], color="k", lw=1, alpha=0.5, label="real transits (AIS)")
    ax.legend(); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    fig.savefig(OUT / "fig_transits.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
