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

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2.0,
    "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold",
})

GRID_SOIL = soil.make_grid()
PARAMS = forest.ForestParams()
SITES = {"cold": forcing.COLD, "warm": forcing.WARM, "tasiapik": forcing.TASIAPIK}


def spun_up(site_name, years=300):
    x0, _ = model.initial_state(GRID_SOIL, PARAMS, SITES[site_name], spinup_years=years)
    return x0
