"""Common style for all figures of the paper (one font, one palette, sizes for the printed page)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

FULL_W = 6.7          # inches, full text width (17 cm)
HALF_W = 3.35         # inches, half text width

_serif = ["Times New Roman", "TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"]
for f in ("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf",
          "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-italic.otf"):
    try:
        font_manager.fontManager.addfont(f)
    except Exception:
        pass

plt.rcParams.update({
    "font.family": "serif", "font.serif": _serif, "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 600, "figure.dpi": 150,
    "lines.linewidth": 1.0,
})

# Okabe-Ito palette, one meaning per colour in all figures
C = {
    "ppo": "#0072B2",        # PPO (discrete)
    "sac": "#E69F00",        # SAC-Discrete
    "cont": "#CC79A7",       # continuous-action agents
    "dqn": "#009E73",        # DQN and Double DQN
    "plan": "#000000",       # Dijkstra, planned
    "exec": "#D55E00",       # Dijkstra, executed by the vessel model
    "direct": "#7f7f7f",     # direct line
    "true": "#000000",       # ground truth
    "lstm": "#0072B2",       # LSTM prediction
    "pers": "#E69F00",       # persistence
    "band": "#56B4E9",       # uncertainty band
    "grey": "#9a9a9a",
}
SCEN = ["Normal", "Storm", "Dense Traffic", "Sparse Traffic"]


_PANELS = {}


def panel(ax, label):
    """Panel label '(a) text' centred below the panel (or below a list of axes), placed when the figure is saved."""
    axs = list(ax) if isinstance(ax, (list, tuple)) else [ax]
    _PANELS.setdefault(axs[0].figure, []).append((axs, label))


def title(ax, text):
    """Column title above a panel (not a panel label)."""
    ax.text(0.5, 1.02, text, transform=ax.transAxes, ha="center", va="bottom", fontsize=9)


def _place_panels(fig):
    labels = _PANELS.pop(fig, [])
    if not labels:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    pad = 4 / 72 * fig.dpi                                      # 4 pt below the lowest tick label or axis label
    for axs, label in labels:
        boxes = [a.get_tightbbox(r) for a in axs]
        x0 = min(b.x0 for b in [a.get_window_extent(r) for a in axs])
        x1 = max(b.x1 for b in [a.get_window_extent(r) for a in axs])
        y = min(b.y0 for b in boxes) - pad
        fx, fy = inv.transform(((x0 + x1) / 2, y))
        fig.text(fx, fy, label, ha="center", va="top", fontsize=9)


def save(fig, path):
    _place_panels(fig)
    fig.savefig(str(path) + ".png", bbox_inches="tight", facecolor="white", pad_inches=0.02)
    fig.savefig(str(path) + ".pdf", bbox_inches="tight", facecolor="white", pad_inches=0.02)
    plt.close(fig)
