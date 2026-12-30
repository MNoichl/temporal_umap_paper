"""The comparison figures: one row per dataset, one panel per method, drawn from the saved fits.

``main`` shows the four datasets of the main text coloured by class, ``main_time`` the same maps coloured by time
with a colour bar under every row; ``arxiv``, ``wikiart`` and ``go_history`` are the single-row figures of the
appendix. Every method's map has equal scales on both coordinates, except ours, which is stretched to its panel,
cropped on y to the bulk of the points and overlaid with its time grid. Nothing is refitted.

    python -m pipeline.figures.comparison                    # all five figures
    python -m pipeline.figures.comparison --figures main arxiv
"""

import argparse
import textwrap

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from temporal_umap.grid import build_grid, draw_grid

from ..config import DATASETS, layout, load
from ..fit import composite
from . import style

METHODS = ["UMAP", "1D UMAP + time", "Aligned UMAP (1D) + time", "IRIS", "Ours"]
HEADINGS = ["UMAP", "UMAP (1D)\n+ time", "Aligned UMAP\n(1D) + time", "IRIS", "Temporal UMAP\n(ours)"]
MAIN = ["adrd", "celegans", "mnist_training", "iris_mouse"]
COMPOSITES = ["1D UMAP + time", "Aligned UMAP (1D) + time"]  # a one-dimensional embedding against the time rank
FIGURES = {"main": MAIN, "main_time": MAIN, "arxiv": ["arxiv"], "wikiart": ["wikiart"], "go_history": ["go_history"]}
LEGEND_COLUMNS = {"adrd": 3, "celegans": 3, "mnist_training": 10, "iris_mouse": 3, "arxiv": 5, "wikiart": 4, "go_history": 4}
CLASSES = {"mnist_training": 10}  # classes with a colour of their own; eight elsewhere
# The times that get a grid line: every `step`, or the listed `values`; round steps chosen from the range otherwise.
TIME_LINES = {"adrd": dict(step=10), "arxiv": dict(step=10), "celegans": dict(step=100), "iris_mouse": dict(step=2),
              "mnist_training": dict(values=[0, 5, 20, 100, 500, 2000]), "wikiart": dict(values=[1500, 1600, 1700, 1800, 1850, 1900, 1950])}
TIME_UNITS = {"adrd": "Publication year", "celegans": "Embryo time (minutes)", "mnist_training": "Training step", "iris_mouse": "Embryonic day"}
FAR = 5.  # our panel is cropped to the points within this many robust standard deviations of the median on y


def dot(n, size):
    """Marker area for n points: `size` up to 12,000 points, shrunk in proportion beyond (not below a tenth)."""
    return size * max(.1, min(1., 12000 / n))


def time_lines(time, step=None, values=None):
    """The time values of the grid lines: the multiples of `step` within the range of `time`, or `values`."""
    if step is None:
        return values
    return np.arange(np.ceil(time.min() / step) * step, time.max() + step * 1e-8, step)


def draw_ours(ax, dataset, z, time, colors, size):
    """Our map stretched to its panel, cropped to the bulk on y, with its time grid."""
    order = np.random.default_rng(0).permutation(len(z))
    style.scatter(ax, z[order], colors[order], size=size)
    style.map_style(ax)
    ax.grid(False)
    low, high = z.min(0), z.max(0)
    middle = np.median(z[:, 1])
    spread = 1.4826 * np.median(np.abs(z[:, 1] - middle))
    kept = np.abs(z[:, 1] - middle) <= FAR * spread
    low[1], high[1] = z[kept, 1].min(), z[kept, 1].max()
    pad = np.maximum(high - low, 1e-9) * .04
    ax.set_aspect("auto")
    ax.set(xlim=(low[0] - pad[0], high[0] + pad[0]), ylim=(low[1] - pad[1], high[1] + pad[1]))
    grid, _ = build_grid(z, time, values=time_lines(time, **TIME_LINES.get(dataset, {})))
    draw_grid(ax, grid, max_labels=3, label_size=7)
    outside = int(((z[:, 1] > high[1] + pad[1]) | (z[:, 1] < low[1] - pad[1])).sum())
    if outside:  # a number for the caption; nothing is written into the figure
        print(f"{dataset}: {outside:,} observations lie outside the cropped view of Ours", flush=True)


def method_axes(ax, method):
    """Name the coordinates of a method's map. IRIS is radial and gets no key."""
    if method == "UMAP":
        style.corner_axes(ax)
    elif method == "Ours":
        style.corner_axes(ax, "Time", "UMAP Y")
    elif method != "IRIS":
        style.corner_axes(ax, "Time", "UMAP 1D")


def comparison(datasets, name, color_time=False):
    """One row per dataset, one column per method; coloured by class, or by time (early to late: dark to light)."""
    style.paper_style()
    width = style.PAPER_WIDTH
    block = 2.05  # inches per dataset: heading, panels and legend
    height = .7 + block * len(datasets)
    fig = plt.figure(figsize=(width, height))
    left, gap, panel_height = .08, .15, 1.3
    panel_width = (width - left - .08 - 4 * gap) / 5
    for col, heading in enumerate(HEADINGS):
        fig.text((left + col * (panel_width + gap) + panel_width / 2) / width, 1 - .05 / height, heading, ha="center", va="top", fontsize=8.5, weight="bold")
    cursor = height - .48
    for row, dataset in enumerate(datasets):
        data = load(dataset)
        time, labels = data["time"], data["label"].astype(str)
        labels[np.isin(labels, ["None", "Other"])] = "NA"
        colors, handles = style.label_colors(labels, CLASSES.get(dataset, 8))
        if color_time:
            norm = matplotlib.colors.Normalize(*np.quantile(time, [.01, .99]))
            colors, handles = matplotlib.colormaps["viridis"](norm(time)), []
        fig.text(left / width, cursor / height, (f"{chr(97 + row)}  " if len(datasets) > 1 else "") + DATASETS[dataset]["title"], fontsize=8, weight="bold", va="top")
        fig.text(1 - .08 / width, cursor / height, f"n = {len(time):,}", fontsize=7, color=".35", ha="right", va="top")
        bottom = cursor - .28 - panel_height
        for col, method in enumerate(METHODS):
            ax = fig.add_axes([(left + col * (panel_width + gap)) / width, bottom / height, panel_width / width, panel_height / height])
            z = layout(dataset, method)
            if method == "Ours":
                draw_ours(ax, dataset, z, time, colors, dot(len(z), .65))
            else:
                if method in COMPOSITES:  # drawn with tied times spread over their share of the time axis; the scored layouts are not
                    z = composite(time, z[:, 1], spread=True)
                style.scatter(ax, z, colors, size=dot(len(z), .65))
                style.map_style(ax)
                if method == "IRIS":  # time is the radius: two circles for orientation, in a square panel
                    for radius in (10, 100):
                        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color=".65", lw=.45, zorder=0))
                    ax.set(xlim=(-105, 105), ylim=(-105, 105))
                    ax.set_aspect("equal", adjustable="box")
            method_axes(ax, method)
        if color_time:  # a colour bar where the class legend sits in the figure by class
            bar = fig.add_axes([.5 - 1.1 / width, (bottom - .2) / height, 2.2 / width, .07 / height])
            scale = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=bar, orientation="horizontal")
            scale.outline.set_visible(False)
            scale.ax.tick_params(labelsize=6.5, length=2, width=.4, pad=1.5, colors=".25")
            scale.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            fig.text(.5 - 1.18 / width, (bottom - .165) / height, TIME_UNITS[dataset], fontsize=7, ha="right", va="center")
        else:
            for handle in handles:
                handle.set_label(textwrap.fill(handle.get_label(), width=44))
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, (bottom - .025) / height), ncol=LEGEND_COLUMNS[dataset], frameon=False,
                       fontsize=7, columnspacing=1., handletextpad=.4, borderaxespad=0, labelspacing=.35)
        cursor -= block
    style.save(fig, f"comparison/{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", nargs="+", default=list(FIGURES), choices=list(FIGURES))
    args = parser.parse_args()
    for name in args.figures:
        comparison(FIGURES[name], name, color_time=name == "main_time")


if __name__ == "__main__":
    main()
