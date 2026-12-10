"""
export_figure_data.py
---------------------
Writes the data behind the map and LSTM figures of the paper into small files, so that the figures can be
redrawn in one style without the raw AIS/ERA5 data. Nothing is retrained; the saved models are used.

  results/figure_data/maps.npz      grid, navigability mask, cost maps of the 4 scenarios, wind/wave/SOG fields
                                    (Normal), Dijkstra and direct routes, deterministic PPO routes of the 10 seeds
  results/figure_data/lstm.npz      June test set: 4 example sequences (truth and LSTM forecast) and the
                                    MAE/RMSE of the LSTM per forecast step
  results/figure_data/mc.npz        MC Dropout (T = 30) on Houston: 4 example sequences with mean and std,
                                    per-sequence mean sigma of the wave height; MAE, RMSE and mean sigma of the
                                    three regions (Houston, Chesapeake Bay, Puget Sound)

Usage (Anaconda Prompt):
  python export_figure_data.py maps    in the folder with run_experiments.py and results/experiments (PPO models)
  python export_figure_data.py lstm    in the folder with results/lstm_model_temporal.pt and ais_merged*/
  python export_figure_data.py         both, when everything is in one folder
Time: about 10-20 min (most of it is loading the AIS files and the 30 MC Dropout passes).
"""
import json
from pathlib import Path

import numpy as np
import torch

import sys

OUT = Path(__file__).resolve().parent / "results" / "figure_data"
OUT.mkdir(parents=True, exist_ok=True)


def rollout(model, cost_map, fields, seed):
    import run_experiments as rx
    """Same deterministic evaluation rollout as make_paper_figures.py."""
    env = rx.MaritimeEnv(cost_map, seed=seed * 1000, fields=fields)
    obs, _ = env.reset()
    done, info = False, {"arrived": False}
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, t, tr, info = env.step(int(a))
        done = t or tr
    return np.array(env.trajectory, dtype=float), bool(info["arrived"])


def export_maps():
    global rx
    import run_experiments as rx
    from stable_baselines3 import PPO
    SCEN = list(rx.SCENARIOS)
    s_ij, g_ij = rx.latlon_to_ij(*rx.START), rx.latlon_to_ij(*rx.GOAL)
    d = {"lats": np.linspace(rx.LAT_MIN, rx.LAT_MAX, rx.GRID_ROWS),
         "lons": np.linspace(rx.LON_MIN, rx.LON_MAX, rx.GRID_COLS),
         "nav": np.asarray(rx.NAV, dtype=bool), "start": np.array(rx.START), "goal": np.array(rx.GOAL),
         "direct": np.array(rx.grid_path_latlons(rx.direct_route(s_ij, g_ij)), dtype=float)}
    for k, scen in enumerate(SCEN):
        cost, fields = rx.build_cost_map(**rx.SCENARIOS[scen], return_fields=True)
        d[f"cost_{k}"] = np.asarray(cost, dtype=float)
        if scen == "Normal":
            d["wind"], d["wave"], d["sog"] = fields[0] * 15.0, fields[1] * 3.0, fields[2] * 15.0
        d[f"dijkstra_{k}"] = np.array(rx.grid_path_latlons(rx.dijkstra(cost, s_ij, g_ij)), dtype=float)
        exp = Path(rx.EXP_DIR) / scen.replace(" ", "_")
        for s in range(rx.N_SEEDS):
            pts, arrived = rollout(PPO.load(str(exp / f"ppo_seed{s}.zip"), device="cpu"), cost, fields, s)
            d[f"ppo_{k}_{s}"] = pts
            d[f"arrived_{k}_{s}"] = np.array(arrived)
        print("maps:", scen)
    np.savez_compressed(OUT / "maps.npz", **d)


def export_lstm():
    import plot_predictions as pp
    preds, trues, out_cols = pp.load_everything()
    idx = pp.find_dynamic_samples(trues, n=4)
    d = {"out_cols": np.array(out_cols), "idx": idx, "pred_samples": preds[idx], "true_samples": trues[idx],
         "mae_step": np.abs(preds - trues).mean(axis=0),                      # (6, 3)
         "rmse_step": np.sqrt(((preds - trues) ** 2).mean(axis=0))}
    np.savez_compressed(OUT / "lstm.npz", **d)
    print("lstm: done,", len(preds), "test sequences")


def export_mc():
    import mc_dropout_generalization as mc
    torch.manual_seed(0); np.random.seed(0)
    import joblib
    scaler_x = joblib.load(Path(mc.RESULTS_DIR) / "scaler_x_temporal.pkl")
    scaler_y = joblib.load(Path(mc.RESULTS_DIR) / "scaler_y_temporal.pkl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_h, y_h, out_cols = mc.load_region_data("Houston", mc.REGIONS["Houston"], max_files=15, name_filter="_2024_06_")
    F = X_h.shape[2]
    model = mc.LSTMPredictor(F, y_h.shape[2]).to(device)
    model.load_state_dict(torch.load(Path(mc.RESULTS_DIR) / "lstm_model_temporal.pt", map_location=device))
    model = mc.enable_mc_dropout(model)
    d, regions = {"out_cols": np.array(out_cols)}, []
    for name, ais_dir in mc.REGIONS.items():
        if name == "Houston":
            X, y = X_h, y_h
        else:
            X, y, _ = mc.load_region_data(name, ais_dir, max_files=10)
            if X is None:
                continue
            if X.shape[2] < F:
                X = np.concatenate([X, np.zeros((*X.shape[:2], F - X.shape[2]), dtype=np.float32)], axis=2)
        res = mc.evaluate_region(model, scaler_x, scaler_y, X, y, out_cols, device)
        if res is None:
            continue
        regions.append(name)
        d[f"mae_{name}"], d[f"rmse_{name}"], d[f"sigma_{name}"] = res["mae"], res["rmse"], res["uncertainty"]
        if name == "Houston":
            trues = res["y_true"]
            # same choice of examples as plot_mc_dropout()
            ranges = [sum(trues[i, :, c].max() - trues[i, :, c].min() for c in range(trues.shape[2]))
                      for i in range(len(trues))]
            top = np.argsort(ranges)[-200:]
            sel = top[::max(1, len(top) // 20)][:12]
            idx = sel[np.linspace(0, len(sel) - 1, 4, dtype=int)]
            d["idx"], d["true_samples"] = idx, trues[idx]
            d["mean_samples"], d["std_samples"] = res["mean_pred"][idx], res["std_pred"][idx]
            w = out_cols.index("wave_hs")
            d["sigma_wave_per_seq"] = res["std_pred"][:, :, w].mean(axis=1)
        print(f"mc: {name}  MAE={np.round(res['mae'], 4)}  sigma={np.round(res['uncertainty'], 4)}")
    d["regions"] = np.array(regions)
    np.savez_compressed(OUT / "mc.npz", **d)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("maps", "all"):
        export_maps()
    if part in ("lstm", "all"):
        export_lstm()
        export_mc()
    print("Done:", OUT)
