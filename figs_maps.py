"""Map figures: cost map (Fig. 3), cost-map fields (Fig. 4) and routes (Fig. 6), from maps.npz.

Usage: python figs_maps.py maps.npz OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

from figstyle import plt, C, SCEN, FULL_W, panel, save

M = np.load(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
LAND = ListedColormap(["#d9d9d9"])
LONS, LATS, NAV = M["lons"], M["lats"], M["nav"]
ASPECT = 1 / np.cos(np.deg2rad(LATS.mean()))
ZOOM = dict(xlim=(-95.40, -94.60), ylim=(29.22, 29.84))


def base(ax, field, cmap, vmin=None, vmax=None, labels=True):
    im = ax.pcolormesh(LONS, LATS, np.ma.masked_where(~NAV, field), cmap=cmap, vmin=vmin, vmax=vmax,
                       shading="nearest", rasterized=True)
    ax.pcolormesh(LONS, LATS, np.ma.masked_where(NAV, np.ones_like(field)), cmap=LAND, shading="nearest",
                  rasterized=True)
    ax.set_aspect(ASPECT)
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    if labels:
        ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    return im


def ends(ax, ms=4):
    ax.plot(M["start"][1], M["start"][0], "o", color="white", mec="black", ms=ms, mew=0.8, zorder=6)
    ax.plot(M["goal"][1], M["goal"][0], "*", color="white", mec="black", ms=ms + 4, mew=0.8, zorder=6)


def fig_cost_map():
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    im = base(ax, M["cost_0"], "YlOrRd", 0, 1)
    ends(ax)
    fig.colorbar(im, ax=ax, label="Cell cost $C(i,j)$", fraction=0.04, pad=0.03)
    save(fig, OUT / "Fig3_cost_map")


def fig_fields():
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 2.0))
    items = [(M["wind"], "Wind (m s$^{-1}$)", "(a) Wind speed (ERA5)"),
             (M["wave"], "$H_s$ (m)", "(b) Wave height (ERA5)"),
             (M["sog"], "SOG (kn)", "(c) Speed over ground (AIS)")]
    for k, (ax, (f, lab, title)) in enumerate(zip(axs, items)):
        im = base(ax, f, "viridis", labels=False)
        ends(ax, ms=3)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
        cb.set_label(lab, fontsize=8)
        ax.set_xlabel("Longitude (°E)")
        if k == 0:
            ax.set_ylabel("Latitude (°N)")
        panel(ax, title)
    fig.tight_layout(w_pad=0.8)
    save(fig, OUT / "Fig4_fields")


def fig_routes():
    fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 5.0), sharex=True, sharey=True)
    for k, (ax, s) in enumerate(zip(axs.flat, SCEN)):
        im = base(ax, M[f"cost_{k}"], "YlOrRd", 0, 1, labels=False)
        d = M["direct"]
        ax.plot(d[:, 1], d[:, 0], color=C["direct"], ls="--", lw=0.9, zorder=3)
        for seed in range(10):
            p = M[f"ppo_{k}_{seed}"]
            ok = bool(M[f"arrived_{k}_{seed}"])
            ax.plot(p[:, 1], p[:, 0], color=C["ppo"], lw=0.7, alpha=0.75, ls="-" if ok else ":", zorder=4)
        g = M[f"dijkstra_{k}"]
        ax.plot(g[:, 1], g[:, 0], color="black", lw=1.3, zorder=5)
        ends(ax)
        ax.set_xlim(*ZOOM["xlim"]); ax.set_ylim(*ZOOM["ylim"])
        panel(ax, f"({'abcd'[k]}) {s}")
    for ax in axs[1]:
        ax.set_xlabel("Longitude (°E)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Latitude (°N)")
    fig.subplots_adjust(wspace=0.08, hspace=0.22, right=0.86, bottom=0.1, top=0.9)
    cax = fig.add_axes([0.88, 0.28, 0.02, 0.45])
    fig.colorbar(im, cax=cax, label="Cell cost $C(i,j)$")
    h = [Line2D([], [], color="black", lw=1.3, label="Dijkstra (= A*)"),
         Line2D([], [], color=C["ppo"], lw=0.8, label="PPO, 10 seeds"),
         Line2D([], [], color=C["ppo"], lw=0.8, ls=":", label="PPO, goal not reached"),
         Line2D([], [], color=C["direct"], lw=0.9, ls="--", label="Direct line (crosses land)"),
         Line2D([], [], marker="o", ls="", color="white", mec="black", label="Start (Port of Houston)"),
         Line2D([], [], marker="*", ls="", color="white", mec="black", ms=8, label="Goal (Bolivar Roads)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.46, 0.9))
    save(fig, OUT / "Fig6_routes")


if __name__ == "__main__":
    fig_cost_map(); fig_fields(); fig_routes()
    print("done:", OUT)
