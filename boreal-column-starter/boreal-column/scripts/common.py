"""Shared setup and plotting style for the scripts."""
import os
import sys

import matplotlib

matplotlib.use("Agg") # for rendering
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bcc import forcing, forest, model, soil  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

# categorical slots, fixed order (blue, orange, aqua, yellow)
C1, C2, C3, C4 = "#2a78d6", "#D49B44", "#5a9e1b", "#555555"
C1_ilqr, C2_ilqr, C3_ilqr = "#083e80", "#79540F", "#085037"
C1_mpc, C2_mpc, C3_mpc = "#042247", "#573B06", "#032418"
C_cold, C_warm =  "#00b0f0", "#c00000"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#00000065"

# plt.rcParams.update({
#     "figure.dpi": 130, "savefig.dpi": 600, "font.size": 10,
#     "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
#     "axes.spines.top": True, "axes.spines.right": True, "axes.grid": True,
#     "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 2.5,
#     "legend.frameon": True, "legend.framealpha":0.5, "axes.titlesize": 12, "axes.titleweight": "bold",
# })

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

font_path = r"C:\Users\ericb\Downloads\Metropolis\Metropolis\Metropolis-Medium.otf"

# Register font
fm.fontManager.addfont(font_path)

# Get font family name
font_name = fm.FontProperties(fname=font_path).get_name()

plt.rcParams.update({
    "font.family": font_name,
    "figure.dpi": 130,
    "savefig.dpi": 600,
    "font.size": 10,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.alpha": 0.5,
    "grid.linewidth": 0.5,
    "lines.linewidth": 2.5,
    "legend.frameon": True,
    "legend.framealpha": 0.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

GRID_SOIL = soil.make_grid()
PARAMS = forest.ForestParams()
SITES = {"cold": forcing.COLD, "warm": forcing.WARM}


def spun_up(site_name, years=300):
    x0, _ = model.initial_state(GRID_SOIL, PARAMS, SITES[site_name], spinup_years=years)
    return x0


