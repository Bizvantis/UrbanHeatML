"""Shared figure styling, colour maps and small drawing helpers."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

from src.config import FIGURES  # noqa: E402

INK, MUTED, GRIDLINE = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# Sequential maps use one hue, light to dark. Residuals diverge around neutral grey.
HEAT = LinearSegmentedColormap.from_list("heat", ["#fff1e8", "#fbc3a2", "#f47230", "#b8440f", "#5c1c02"])
GREEN = LinearSegmentedColormap.from_list("green", ["#f1f7f0", "#a5d3a8", "#3f9e4c", "#0b5c1a"])
DENSITY = LinearSegmentedColormap.from_list("density", ["#e3effd", "#84b9f3", "#257de0", "#0e3d7e"])
RESIDUAL = LinearSegmentedColormap.from_list("residual", ["#0f4a96", "#519ced", "#efefef", "#ec4647", "#8e1718"])
for _m in (HEAT, GREEN, RESIDUAL):
    _m.set_bad("#ffffff00")
# ESA's published WorldCover legend colours, which map readers already know.
LAND_COVER = {10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000", 60: "#b4b4b4",
              80: "#0064c8", 90: "#0096a0"}
MODEL_LABELS = {"mean_baseline": "Mean baseline", "scene_mean_baseline": "Scene-mean baseline",
                "linear_regression": "Linear regression", "random_forest": "Random Forest", "lightgbm": "LightGBM"}
MODEL_LABELS |= {f"{k}_refit": f"{v}, refitted" for k, v in list(MODEL_LABELS.items())}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDLINE, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "legend.frameon": False})


def extent_km(grid):
    """Map extent in km from the south-west corner."""
    return (0, grid.width * grid.transform.a / 1000, 0, grid.height * grid.transform.a / 1000)


def show_map(ax, data, grid, title, cmap, vmin=None, vmax=None):
    im = ax.imshow(data, extent=extent_km(grid), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def scale_bar(ax, km=3):
    """Drawn in the empty corner south-east of the study area."""
    ax.plot([11.6, 11.6 + km], [1.3, 1.3], color=INK, lw=2, solid_capstyle="butt")
    ax.text(11.6 + km / 2, 1.0, f"{km} km", ha="center", va="top", fontsize=8, color=MUTED)


def land_cover_map():
    """(cmap, code -> index) for drawing the categorical layer."""
    return ListedColormap(list(LAND_COVER.values())), {c: i for i, c in enumerate(LAND_COVER)}


def robust_limits(*arrays, q=(1, 99)):
    v = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays])
    return tuple(np.percentile(v, q))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path
