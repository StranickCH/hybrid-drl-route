# Section 5.10 — unseen and time-varying cost maps

Code and results of Section 5.10 of the paper (Table 9, Fig. 12). The scripts run inside this repository:
they import `run_experiments.py` (grid, navigability mask, `MaritimeEnv`, Dijkstra, scoring) and
`planners_compare.py` (pure-pursuit follower) unchanged. The only new pieces are an hourly cost-map provider
on the paper grid and a time-aware environment with two hooks (`s510e.py`).

## Data

Hourly ERA5 single-level fields (u10, v10, significant wave height) for the Houston box, January–June 2024:

```
python download_era5_hourly_houston.py      # CDS account and ~/.cdsapirc needed; a few MB
```

The files go to `./era5_hourly_houston/` (or the folder in the environment variable `HDR_ERA5_HOURLY`).
The AIS traffic field is taken from the paper's cost map (`build_cost_map`, Normal scenario), so the merged
AIS files of the main experiment must be present as for Sections 5.4–5.9. Extra dependency: `h5py`.

## Running

| step | command | output (results/section510/) | time* |
|---|---|---|---|
| train 10 PPO-static + 10 PPO-dist seeds (entropy 0.01, CPU) | `python s510e.py train` | `models/ppo_{static,dist}_seed{0..9}.zip` | ~8 h |
| protocol A, 30 episodes per seed and departure | `python s510g.py evalA 30` | `per_episode_A_30.csv` | ~1.5 h |
| protocol B, 30 episodes | `python s510g.py evalB 30` | `per_episode_B_30.csv` | ~3 h |
| re-planning churn on the frozen map | `python s510h.py staticB 30` | `static_B_30.csv`, `within_voyage_30.md` | ~1 h |
| Table 9 | `python table9_30.py results/section510` | `table9_30.md` | s |
| **paper numbers** (land = 1.0 in the metric, re-planner on the hour change, 30-episode control, reproducibility of one seed) | `python s510i.py all` | `recheck/` | ~3.5 h |
| Fig. 12 | `python fig12e.py` | `recheck/fig12.png`, `.pdf` | min |

\*Intel i9, CPU only. The trained models are included, so the evaluation can be repeated without training.

## Where the numbers of the paper come from

All numbers of Section 5.10 (text, Table 9, abstract, conclusion 6) come from `results/section510/recheck/`:

- `table9_30.md` — Table 9 and the within-voyage effect (written by `table9_30.py` from the three CSV files next to it);
- `control_30_land1.md` — the control (PPO-static on its own training map);
- `repro_seed0.md` — PPO-dist seed 0 retrained with the same code reproduces the stored model bit for bit;
- `recheck_summary.md` — the re-check against the first run: arrival is identical in every agent/seed/departure.

`results/section510/*.csv` (one level up) is the first run with the original scoring (non-navigable cells at
their weather cost, re-planner on `round(hour)`); it is kept for comparison. `s510g.py` still prints a
static churn of +0.37 % from an earlier 10-start run; the paper uses the paired value from `static_B_30.csv`.

## Files

| file | role |
|---|---|
| `era5_hourly.py` | hourly ERA5 reader (h5py) and bilinear interpolation |
| `download_era5_hourly_houston.py` | CDS download, January–June 2024 |
| `s510e.py` | provider C(t) on the paper grid, `TimeVaryingEnv`, training, frozen controller |
| `s510f.py` | paired references, fixed re-planner (`ReplanFixed`) |
| `s510g.py` | protocols A and B at 30 episodes per seed and departure |
| `s510h.py` | re-planning churn on the frozen map, within-voyage effect |
| `s510i.py` | re-check: land = 1.0, re-planner on the hour, control, reproducibility, comparison |
| `table9_30.py` | Table 9 from the CSV files |
| `fig12e.py` | Fig. 12 |
