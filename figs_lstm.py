"""LSTM figures: forecasts (Fig. 1), error by forecast step (Fig. 2), MC Dropout with the distribution of the
predictive sigma (Fig. 9) and the cross-region test (Fig. 10), from lstm.npz and mc.npz.

Usage: python figs_lstm.py lstm.npz mc.npz OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figstyle import plt, C, FULL_W, panel, title, save

L, M = np.load(sys.argv[1]), np.load(sys.argv[2])
OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
VARS = {"wind_u": ("$u_{10}$ (m s$^{-1}$)", "Wind $u$"), "wind_v": ("$v_{10}$ (m s$^{-1}$)", "Wind $v$"),
        "wave_hs": ("$H_s$ (m)", "Wave height")}
STEPS = np.arange(1, 7)


def row_span(arrs, pad=0.12):
    """One y-span per row, so that the panels of a row share the scale."""
    return max(np.ptp(np.concatenate([np.ravel(a) for a in arr])) for arr in arrs) * (1 + 2 * pad)


def set_span(ax, values, span):
    mid = (np.max(values) + np.min(values)) / 2
    ax.set_ylim(mid - span / 2, mid + span / 2)


def fig_forecasts():
    cols = [str(c) for c in L["out_cols"]]
    tr, pr = L["true_samples"], L["pred_samples"]           # (4, 6, 3)
    fig, axs = plt.subplots(3, 4, figsize=(FULL_W, 4.6), sharex=True)
    for r, name in enumerate(cols):
        span = row_span([[tr[i, :, r], pr[i, :, r]] for i in range(4)])
        for i in range(4):
            ax = axs[r, i]
            ax.plot(STEPS, tr[i, :, r], "o-", color=C["true"], ms=3, lw=0.9)
            ax.plot(STEPS, pr[i, :, r], "s--", color=C["lstm"], ms=3, lw=0.9)
            set_span(ax, np.r_[tr[i, :, r], pr[i, :, r]], span)
            ax.ticklabel_format(axis="y", useOffset=False)
            if i == 0:
                ax.set_ylabel(VARS[name][0])
            if r == 0:
                title(ax, f"Sequence {i + 1}")
            if r == 2:
                ax.set_xlabel("Forecast step")
            ax.set_xticks(STEPS)
    h = [Line2D([], [], color=C["true"], marker="o", ms=3, label="AIS/ERA5 value (truth)"),
         Line2D([], [], color=C["lstm"], marker="s", ls="--", ms=3, label="LSTM forecast")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    save(fig, OUT / "Fig1_forecasts")


def fig_error_by_step():
    cols = [str(c) for c in L["out_cols"]]
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 1.9))
    for k, (ax, name) in enumerate(zip(axs, cols)):
        ax.plot(STEPS, L["mae_step"][:, k], "o-", color=C["lstm"], ms=3, label="MAE")
        ax.plot(STEPS, L["rmse_step"][:, k], "s--", color=C["lstm"], ms=3, mfc="white", label="RMSE")
        ax.set_xticks(STEPS); ax.set_xlabel("Forecast step"); ax.set_ylim(bottom=0)
        ax.set_ylabel("Error, " + VARS[name][0])
        panel(ax, f"({'abc'[k]}) {VARS[name][1]}")
    axs[0].legend(loc="upper left")
    fig.tight_layout(w_pad=1.2)
    save(fig, OUT / "Fig2_error_by_step")


def fig_mc():
    cols = [str(c) for c in M["out_cols"]]
    tr, mu, sd = M["true_samples"], M["mean_samples"], M["std_samples"]
    fig = plt.figure(figsize=(FULL_W, 6.0))
    grid = []
    gs = fig.add_gridspec(5, 4, height_ratios=[1, 1, 1, 0.5, 1.05], hspace=0.55, wspace=0.35)
    for r, name in enumerate(cols):
        span = row_span([[tr[i, :, r], mu[i, :, r] - 2 * sd[i, :, r], mu[i, :, r] + 2 * sd[i, :, r]]
                         for i in range(4)], pad=0.05)
        for i in range(4):
            ax = fig.add_subplot(gs[r, i])
            grid.append(ax)
            ax.fill_between(STEPS, mu[i, :, r] - 2 * sd[i, :, r], mu[i, :, r] + 2 * sd[i, :, r],
                            color=C["band"], alpha=0.3, lw=0)
            ax.plot(STEPS, tr[i, :, r], "o-", color=C["true"], ms=3, lw=0.9)
            ax.plot(STEPS, mu[i, :, r], "s--", color=C["lstm"], ms=3, lw=0.9)
            set_span(ax, np.r_[tr[i, :, r], mu[i, :, r] - 2 * sd[i, :, r], mu[i, :, r] + 2 * sd[i, :, r]], span)
            ax.set_xticks(STEPS)
            if i == 0:
                ax.set_ylabel(VARS[name][0])
            if r == 0:
                title(ax, f"Sequence {i + 1}")
            if r == 2:
                ax.set_xlabel("Forecast step")
    panel(grid, "(a) Four test sequences")
    ax = fig.add_subplot(gs[4, 1:3])
    s = M["sigma_wave_per_seq"]
    ax.hist(s, bins=40, color=C["band"], edgecolor="white", lw=0.3)
    ax.axvline(s.mean(), color="black", ls="--", lw=0.9)
    ax.text(s.mean(), ax.get_ylim()[1] * 0.95, f"  mean $\\sigma$ = {s.mean():.3f} m", va="top", fontsize=8)
    ax.set_xlabel("Mean predictive $\\sigma$ of $H_s$ per sequence (m)"); ax.set_ylabel("Sequences")
    panel(ax, "(b) Predictive $\\sigma$ of the wave height")
    h = [Line2D([], [], color=C["true"], marker="o", ms=3, label="Truth"),
         Line2D([], [], color=C["lstm"], marker="s", ls="--", ms=3, label="MC mean"),
         Patch(facecolor=C["band"], alpha=0.3, label="±2$\\sigma$")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.905))
    save(fig, OUT / "Fig9_mc_dropout")


def fig_regions():
    cols = [str(c) for c in M["out_cols"]]
    regions = [str(r) for r in M["regions"]]
    names = {"Houston": "Houston\n(June test)", "Chesapeake": "Chesapeake\n(zero-shot)",
             "PugetSound": "Puget Sound\n(zero-shot)"}
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.2))
    x = np.arange(len(regions))
    for k, (ax, name) in enumerate(zip(axs, cols)):
        mae = [M[f"mae_{r}"][k] for r in regions]
        rmse = [M[f"rmse_{r}"][k] for r in regions]
        sig = [M[f"sigma_{r}"][k] for r in regions]
        ax.bar(x - 0.2, mae, 0.38, color=C["lstm"], label="MAE")
        ax.bar(x + 0.2, rmse, 0.38, color=C["lstm"], alpha=0.4, label="RMSE")
        ax.plot(x, sig, "D", color=C["exec"], ms=4, label="mean $\\sigma$", zorder=4)
        for xi, v in zip(x, mae):
            ax.text(xi - 0.2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x); ax.set_xticklabels([names.get(r, r) for r in regions], fontsize=7)
        ax.set_ylabel("Error, " + VARS[name][0])
        panel(ax, f"({'abc'[k]}) {VARS[name][1]}")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    for ax in axs:
        ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
    fig.tight_layout(w_pad=1.2)
    save(fig, OUT / "Fig10_cross_region")


if __name__ == "__main__":
    fig_forecasts(); fig_error_by_step(); fig_mc(); fig_regions()
    print("done:", OUT)
