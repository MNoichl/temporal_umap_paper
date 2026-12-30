"""The method schematic: from data with timestamps to UMAP, the added force, and the map with a time axis.

Panels a, b and d are computed from the branching random walk of the package (``temporal_umap.datasets``, 80,000
points, sixteen final branches): (a) its first two principal components, (b) UMAP, (d) our map with its time grid.
Panel c is a drawing of the forces on one point. The two fits take about a minute and are not saved.

    python -m pipeline.figures.schematic
"""

import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, PathPatch
from matplotlib.path import Path
from scipy.ndimage import gaussian_filter, map_coordinates

from ..config import SEED
from ..fit import UMAP_SETTINGS
from . import style

FORMULA = pathlib.Path(__file__).parent / "formula/loss.png"
PULL, ATTRACT, REPEL = "#d62728", "#1f77b4", ".45"
# The time grid of panel d is drawn as rows of dots: plain lines near the points, thinning out away from them.
GRID_COLOR = "#59646c"
GRID_STROKES = {"cross": (.35, .35), "decades": (.62, .5)}  # opacity and width in points, of the cross lines and the lines of equal time
BLUR = .075       # width of the blur of the point density, as a share of the panel's shorter side
FULL = .2         # the rows are plain lines where the blurred density exceeds its value at this share of the points
GAIN = 25.        # factor on the density: in a small panel the rows stay plain lines across the tree and thin out only at its fringe
SPACING = .3 * .5  # dot spacing at full density, in points: under a third of the widest line, so the dots merge into a line
FAINTEST = .01    # no dots below this share of the full density


def density_field(ax, points):
    """A function from data coordinates to the blurred density of the plotted `points`, 1 where the rows are plain lines."""
    scale = 72 / ax.figure.dpi
    box = ax.get_window_extent()
    blur = BLUR * min(box.width, box.height) * scale  # points on paper
    cell = blur / 6
    shown = ax.transData.transform(points) * scale
    low = np.array([box.x0, box.y0]) * scale - 4 * blur
    shape = np.ceil((np.array([box.width, box.height]) * scale + 8 * blur) / cell).astype(int)
    counts = np.histogram2d(*((shown - low) / cell).T, bins=shape, range=[(0, shape[0]), (0, shape[1])])[0]
    blurred = gaussian_filter(counts, blur / cell, mode="constant")
    read = lambda where: map_coordinates(blurred, ((ax.transData.transform(where) * scale - low) / cell - .5).T, order=1, mode="constant")
    full = np.quantile(read(points), FULL)
    return lambda where: read(where) / full


def dots_along(ax, line, level):
    """Dot positions (data coordinates) along `line`, as many per length as the relative density `level` asks for."""
    scale = 72 / ax.figure.dpi
    shown = ax.transData.transform(line) * scale
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(shown, axis=0).T))]
    if along[-1] <= 0:
        return np.empty((0, 2))
    fine = np.linspace(0, along[-1], max(int(along[-1] / .25), 2))
    level = np.clip(np.interp(fine, along, level), 0, 1)
    # One dot wherever the accumulated density passes a whole number, so that the spacing follows the level smoothly.
    density = np.where(level < FAINTEST, 0, level / SPACING)
    total = np.r_[0, np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(fine))]
    at = np.arange(.5, total[-1], 1)
    if not len(at):
        return np.empty((0, 2))
    keep = np.r_[True, np.diff(total) > 0]
    positions = np.interp(at, total[keep], fine[keep])
    return ax.transData.inverted().transform(np.column_stack([np.interp(positions, along, shown[:, k]) for k in (0, 1)]) / scale)


def draw_dotted_grid(ax, grid, points):
    """Draw the curves of a time grid (``temporal_umap.grid.build_grid``) over the plotted `points` as rows of dots.
    Call it once the limits of the axes are final."""
    density = density_field(ax, np.asarray(points, dtype=float))
    circle = Path.unit_circle()
    for family, (opacity, width) in GRID_STROKES.items():
        lines = [np.asarray(curve["xy"], dtype=float) for curve in grid[family]]
        dots = np.concatenate([np.empty((0, 2)), *(dots_along(ax, line, GAIN * density(line)) for line in lines)])
        if not len(dots):
            continue
        centres = ax.transData.transform(dots) / ax.figure.dpi  # inches on the figure
        # All dots of one family are filled as a single shape, so that overlapping dots are no darker than single ones.
        vertices = (centres[:, None, :] + circle.vertices[None] * width / 144).reshape(-1, 2)
        ax.add_artist(PathPatch(Path(vertices, np.tile(circle.codes, len(centres))), transform=ax.figure.dpi_scale_trans, linewidth=0,
                                facecolor=GRID_COLOR, alpha=opacity, zorder=2))


def schematic():
    import umap
    from sklearn.decomposition import PCA
    from temporal_umap import TemporalUMAP
    from temporal_umap.grid import build_grid
    style.paper_style()
    from temporal_umap.datasets import branching_walk
    X, time, _ = branching_walk(random_state=SEED)
    stock = umap.UMAP(**UMAP_SETTINGS).fit(X)
    ours = TemporalUMAP(random_state=SEED).fit_transform(X, time)
    rank = np.argsort(np.argsort(time)) / len(time)

    fig = plt.figure(figsize=(style.PAPER_WIDTH, 2.1))
    width, gap, bottom, height = .225, .028, .04, .78
    axes = [fig.add_axes([.01 + k * (width + gap), bottom, width, height]) for k in range(4)]
    for k, (ax, title) in enumerate(zip(axes, ["Data with timestamps", "Stock UMAP", "Add one force", "Temporal UMAP (ours)"])):
        style.map_style(ax)
        fig.text(.01 + k * (width + gap), bottom + 1.04 * height, f"{'abcd'[k]}  {title}", fontsize=8, weight="bold", va="bottom", ha="left")

    def cloud(ax, z):
        ax.scatter(z[:, 0], z[:, 1], s=.25, c=rank, cmap="viridis", vmin=0, vmax=1, alpha=.8, edgecolors="w", linewidths=0, zorder=2, rasterized=True)
        ax.margins(.06)

    cloud(axes[0], PCA(2, random_state=0).fit_transform(X))
    style.corner_axes(axes[0], "PC 1", "PC 2")
    cloud(axes[1], stock.embedding_)
    style.corner_axes(axes[1])
    cloud(axes[3], ours)
    axes[3].set(xlim=axes[3].get_xlim(), ylim=axes[3].get_ylim())  # the grid needs the final limits
    draw_dotted_grid(axes[3], build_grid(ours, time)[0], ours)
    axes[3].grid(False)
    style.corner_axes(axes[3], "Time", "UMAP Y")

    # Panel c: the forces on one point, over bands of time.
    ax = axes[2]
    ax.set(xlim=(0, 1), ylim=(0, 1))
    slots = np.linspace(0, 1, 8)
    viridis = plt.get_cmap("viridis")
    for k in range(7):
        ax.axvspan(slots[k], slots[k + 1], color=viridis((k + .5) / 7), alpha=.13, lw=0)
    home = 5
    for edge in (slots[home], slots[home + 1]):  # the two sides of the point's time slot, ending above the formula
        ax.plot([edge, edge], [.17, 1], color=PULL, lw=.9, ls=(0, (3, 2)), zorder=2)
    point, friends, stranger = np.array([.33, .56]), np.array([[.2, .8], [.12, .47]]), np.array([.2, .26])

    def arrow(start, end, color, lw=1.1):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, shrinkA=3.5, shrinkB=1, zorder=4))

    for friend in friends:
        ax.plot(*np.column_stack([point, friend]), color=".55", lw=.5, zorder=1)
        arrow(point, point + .52 * (friend - point), ATTRACT)
    # Repulsion: a dashed line from a random point, ending in an arrow that pushes on the point.
    ax.plot(*np.column_stack([stranger, point]), color=REPEL, lw=.6, ls=(0, (2.5, 2)), zorder=1)
    ax.add_patch(FancyArrowPatch(stranger + .55 * (point - stranger), point, arrowstyle="-|>", mutation_scale=7, color=REPEL, lw=1.1, shrinkA=0, shrinkB=3.5, zorder=4))
    arrow(point, (slots[home] + .02, point[1]), PULL, 1.5)
    ax.scatter(*np.vstack([friends, stranger]).T, s=20, c=[viridis(value) for value in (.72, .7, .2)], edgecolors="w", linewidths=.5, zorder=5)
    ax.scatter(*point, s=34, color=viridis((home + .5) / 7), edgecolors="k", linewidths=.8, zorder=6)
    ax.text(.03, .97, "attraction to\nneighbours", fontsize=5.8, color=ATTRACT, va="top", linespacing=.95)
    ax.text(.27, .31, "repulsion from\nrandom points", fontsize=5.8, color=REPEL, va="top", linespacing=.95)
    ax.text(.51, .52, "pull into its\ntime slot (new)", fontsize=5.8, color=PULL, va="top", ha="center", linespacing=.95, weight="bold")
    # The loss, typeset by LaTeX (formula/loss.tex, rendered to loss.png by formula/render.py) and pasted in as a picture.
    formula = plt.imread(FORMULA)
    box = ax.get_position()
    wide = .85  # of the panel's width
    tall = wide * formula.shape[0] / formula.shape[1] * (box.width * fig.get_figwidth()) / (box.height * fig.get_figheight())
    ax.imshow(formula, extent=(.565 - wide / 2, .565 + wide / 2, .075 - tall / 2, .075 + tall / 2), aspect="auto", interpolation="lanczos", zorder=6)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    style.corner_axes(ax, "Time", "UMAP Y")

    # One colour bar for the time colours of panels a, b and d.
    bar = fig.add_axes([.8, .955, .15, .022])
    fig.colorbar(matplotlib.cm.ScalarMappable(cmap="viridis"), cax=bar, orientation="horizontal", ticks=[])
    bar.text(-.04, .5, "colour: time, early", transform=bar.transAxes, fontsize=6, ha="right", va="center")
    bar.text(1.04, .5, "late", transform=bar.transAxes, fontsize=6, ha="left", va="center")
    style.save(fig, "schematic/schematic", png_dpi=300)


if __name__ == "__main__":
    schematic()
