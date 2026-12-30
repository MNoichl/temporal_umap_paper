"""The Reddit communities map: a score other than time on the x-axis.

10,006 subreddits of Waller & Anderson (2021), embedded by who comments where. Their partisan score (left wing to
right wing) takes the place of time. Left column: ordinary UMAP; right column: ours. Top row: coloured by the
partisan score (standardised, colours saturate beyond 3 SD), on our map with the fitted score guides (the darker
line is score zero) and some well-known communities named. Bottom row: coloured by the authors' 30 clusters, with
the names of the clusters of at least 200 communities, sized by the number of communities.

Both methods use 20 nearest neighbours in cosine distance; ours is the package with its defaults.

Needs data/processed/reddit/dataset.npz (python -m pipeline.datasets.reddit) and, for the figure, the packages
pylabeladjust (cluster names without overlaps), datamapplot and colorspacious (cluster colours from the positions
of the clusters on the map).

    python -m pipeline.figures.reddit            # fit (if not fitted yet) and figure
    python -m pipeline.figures.reddit figure

Writes the fits to runs/reddit/umap.npz and ours.npz and the figure to results/figures/reddit/reddit_partisan.pdf
and .png.
"""

import argparse
import contextlib
import importlib.metadata
import importlib.util
import io
import random
import sys
import textwrap

import numpy as np

from ..config import DATA, FIGURES, RUNS, SEED
from .corner_key import corner_axes
from .style import PAPER_WIDTH, PDF_DPI_LARGE, map_style, paper_style, save_pdf

FITS = RUNS / "reddit"
OUTPUT = FIGURES / "reddit"
# Single communities named on our score map: name -> offset of the text from the point, in print points.
COMMUNITIES = {"democrats": (12, 18), "lgbt": (12, -8), "atheism": (14, -10), "TwoXChromosomes": (10, -9), "science": (10, 9), "news": (-10, -12),
               "nfl": (-12, 8), "gaming": (-12, 7), "pcmasterrace": (-12, 8), "anime": (-12, 6), "NASCAR": (-10, -9), "guns": (-14, 12),
               "The_Donald": (-18, 9), "Conservative": (-16, -8), "Christianity": (-10, -34)}
SCORE_GUIDES = np.arange(-.3, .41, .1)  # partisan scores that get a guide line
MIN_LABEL_COMMUNITIES = 200             # clusters with fewer communities are not named
LABEL_POINTS = (4., 10.)                # font sizes of the smallest and the largest named cluster
BOLD_LABEL_MIN_POINTS = 8.
LABEL_COLOR = "#000000"
CENTRAL_GUIDE_COLOR = "#27343d"
CENTRAL_GUIDE_WIDTH = 1.35


def load():
    with np.load(DATA / "reddit" / "dataset.npz", allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def fit():
    """Ordinary UMAP and ours on the embeddings, with the partisan score as the time of ours."""
    import temporal_umap
    import umap
    if (FITS / "umap.npz").exists() and (FITS / "ours.npz").exists():
        print(f"Keeping the fits in {FITS}", flush=True)
        return
    data = load()
    FITS.mkdir(parents=True, exist_ok=True)
    stock = umap.UMAP(n_neighbors=20, min_dist=.1, n_epochs=500, metric="cosine", random_state=SEED, compatibility_layout=False).fit_transform(data["X"])
    np.savez_compressed(FITS / "umap.npz", layout=stock.astype(np.float32))
    ours = temporal_umap.TemporalUMAP(metric="cosine", random_state=SEED).fit_transform(data["X"], data["score"])
    np.savez_compressed(FITS / "ours.npz", layout=ours.astype(np.float32))
    print(f"Fitted UMAP and ours on {len(stock):,} communities", flush=True)


def spatial_palette(xy, centres):
    """One colour per cluster from where it lies on the map, by DataMapPlot's `palette_from_datamap`.

    The helper's file is loaded on its own, without importing the package and its web renderer.
    """
    path = importlib.metadata.distribution("datamapplot").locate_file("datamapplot/palette_handling.py")
    spec = importlib.util.spec_from_file_location("_datamapplot_palette_handling", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.palette_from_datamap(xy, centres, min_lightness=35)


def scatter(ax, xy, values, cmap=None, norm=None):
    order = np.random.default_rng(42).permutation(len(xy))
    ax.scatter(*xy[order].T, c=np.asarray(values)[order], cmap=cmap, norm=norm, s=.9, alpha=.82, linewidths=0, rasterized=True)
    low, high = xy.min(0), xy.max(0)
    pad = (high - low) * .035
    ax.set(xlim=(low[0] - pad[0], high[0] + pad[0]), ylim=(low[1] - pad[1], high[1] + pad[1]))
    ax.set_aspect("auto")
    ax.grid(False)
    map_style(ax)


def score_guides(ax, grid, labels):
    """The fitted score guides, fading where there are no points, with the guide of score zero drawn stronger."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba
    from temporal_umap.grid import draw_grid
    draw_grid(ax, grid, labels=labels, max_labels=5, label_size=8)
    for curve in grid["decades"]:
        if abs(curve["value"]) < 1e-8:
            points, support = np.asarray(curve["xy"]), np.asarray(curve["support"])
            rgba = np.tile(to_rgba(CENTRAL_GUIDE_COLOR), (len(points) - 1, 1))
            rgba[:, 3] = .92 * np.sqrt(np.clip(np.minimum(support[:-1], support[1:]), 0, 1))
            ax.add_collection(LineCollection(np.stack([points[:-1], points[1:]], axis=1), colors=rgba, linewidths=CENTRAL_GUIDE_WIDTH,
                                             capstyle="round", antialiaseds=True, zorder=2.5), autolim=False)


def community_labels(ax, xy, names, wanted):
    """Name single communities: a ring on the point, the name beside it."""
    import matplotlib.patheffects as effects
    index = {name: i for i, name in enumerate(names.astype(str))}
    for name, (dx, dy) in wanted.items():
        point = xy[index[name]]
        ax.scatter(*point, s=9, facecolors="none", edgecolors="#111111", linewidths=.5, zorder=7)
        ax.annotate(f"r/{name}", point, xytext=(dx, dy), textcoords="offset points", fontsize=5.5, weight="bold", color=LABEL_COLOR, zorder=8,
                    ha="left" if dx > 0 else "right" if dx < 0 else "center", va="center" if dx else "bottom" if dy > 0 else "top",
                    arrowprops=dict(arrowstyle="-", color="#333333", lw=.35, shrinkA=.5, shrinkB=1.5),
                    path_effects=[effects.withStroke(linewidth=1.4, foreground="white", alpha=.95)])


def cluster_labels(fig, ax, medians, cluster_names, counts):
    """Write the names of the larger clusters on a map, at the cluster medians, moved apart until none overlap.

    The font size grows with the logarithm of the number of communities. A name that had to move far from its
    median is tied to it by a fine line.
    """
    import matplotlib.patheffects as effects
    import pandas as pd
    from matplotlib.transforms import Bbox
    from pylabeladjust import adjust_labels
    keep = counts >= MIN_LABEL_COMMUNITIES
    medians, cluster_names = medians[keep], [name for name, show in zip(cluster_names, keep) if show]
    log_counts = np.log(counts[keep])
    weights = (log_counts - log_counts.min()) / max(float(np.ptp(log_counts)), 1e-12)
    font_sizes = LABEL_POINTS[0] + weights * (LABEL_POINTS[1] - LABEL_POINTS[0])
    texts = [ax.text(*median, textwrap.fill(name, width=19, break_long_words=False, break_on_hyphens=False), ha="center", va="center",
                     fontsize=fontsize, weight="bold" if fontsize >= BOLD_LABEL_MIN_POINTS else "normal", linespacing=.96, color=LABEL_COLOR,
                     zorder=6, path_effects=[effects.withStroke(linewidth=1.5, foreground="white", alpha=.95)])
             for median, name, fontsize in zip(medians, cluster_names, font_sizes)]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer) for text in texts]
    rectangles = pd.DataFrame([[box.x0, box.y0, box.width, box.height] for box in boxes], columns=["x", "y", "width", "height"])
    # The names are moved in pixels, so that the shape of the panel is respected, and only away from each other.
    random.seed(42)
    placed = rectangles.copy()
    inset = renderer.points_to_pixels(2)
    for _ in range(8):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            placed = adjust_labels(placed, speed=rectangles.width.mean() * .10, adjust_by_size=False, radius_scale=1.05, max_iterations=150,
                                   margin=renderer.points_to_pixels(1.8), margin_type="absolute", plot_progress=False)
        # Names at the edge are kept inside the panel; if that makes them overlap again, they are moved once more.
        placed["x"] = np.clip(placed.x, ax.bbox.x0 + inset, ax.bbox.x1 - inset - placed.width)
        placed["y"] = np.clip(placed.y, ax.bbox.y0 + inset, ax.bbox.y1 - inset - placed.height)
        bounds = [Bbox.from_bounds(row.x, row.y, row.width, row.height).padded(renderer.points_to_pixels(.8)) for _, row in placed.iterrows()]
        if not any(box.overlaps(other) for i, box in enumerate(bounds) for other in bounds[i + 1:]):
            break
    for text, (_, row) in zip(texts, placed.iterrows()):
        text.set_position(ax.transData.inverted().transform([row.x + row.width / 2, row.y + row.height / 2]))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer).padded(renderer.points_to_pixels(.8)) for text in texts]
    if any(box.overlaps(other) for i, box in enumerate(boxes) for other in boxes[i + 1:]):
        raise ValueError("Some cluster names still overlap")
    for median, text in zip(medians, texts):
        position = np.asarray(text.get_position())
        if np.linalg.norm(ax.transData.transform(position) - ax.transData.transform(median)) > renderer.points_to_pixels(14):
            ax.plot([median[0], position[0]], [median[1], position[1]], color="#4a4a4a", lw=.4, alpha=.55, zorder=5,
                    path_effects=[effects.withStroke(linewidth=1, foreground="white", alpha=.6)])


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, to_rgb
    from temporal_umap.grid import build_grid
    paper_style()
    data = load()
    names, target = data["community"], data["score"]
    layouts = {}
    for method in ("umap", "ours"):
        with np.load(FITS / f"{method}.npz") as saved:
            layouts[method] = saved["layout"]

    clusters, mapped = np.unique(data["cluster_id"], return_inverse=True)
    cluster_names = [str(data["cluster_name"][data["cluster_id"] == cluster][0]) for cluster in clusters]
    counts = np.bincount(mapped)
    medians = {method: np.array([np.median(xy[data["cluster_id"] == cluster], axis=0) for cluster in clusters]) for method, xy in layouts.items()}
    # One palette, made from the positions of the clusters on the UMAP map and used on both maps.
    colors = spatial_palette(layouts["umap"], medians["umap"])
    point_colors = np.array([to_rgb(colors[index]) for index in mapped])
    score = (target - target.mean()) / target.std()
    cmap, norm = plt.get_cmap("coolwarm"), Normalize(-3, 3, clip=True)
    grid, _ = build_grid(layouts["ours"], target, values=SCORE_GUIDES)
    for curve in grid["decades"]:
        curve["label"] = "0" if abs(curve["value"]) < 1e-8 else f"{curve['value']:.1f}"

    fig = plt.figure(figsize=(PAPER_WIDTH, 7.9))
    axes = {}
    for method, title, left, width in [("umap", "UMAP", .035, .285), ("ours", "Temporal UMAP (ours)", .365, .61)]:
        for coloring, bottom in [("score", .585), ("clusters", .045)]:
            ax = axes[method, coloring] = fig.add_axes([left, bottom, width, .355])
            if coloring == "score":
                scatter(ax, layouts[method], score, cmap=cmap, norm=norm)
            else:
                scatter(ax, layouts[method], point_colors)
            ax.set_title(f"{title}  |  {'Partisan score' if coloring == 'score' else 'Published clusters'}", fontsize=8, loc="left", pad=15)
            if method == "ours":
                score_guides(ax, grid, labels=coloring == "score")
            corner_axes(ax, "UMAP x" if method == "umap" else "Partisan score", "UMAP y")
    community_labels(axes["ours", "score"], layouts["ours"], names, COMMUNITIES)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([.31, .515, .43, .012]), orientation="horizontal", extend="both")
    bar.set_ticks([-3, -1.5, 0, 1.5, 3])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=2, width=.5)
    for x, label, ha in [(0, "Left wing", "left"), (.5, "Partisan score (SD)", "center"), (1, "Right wing", "right")]:
        bar.ax.text(x, -2.5, label, transform=bar.ax.transAxes, fontsize=7, ha=ha, va="top")
    for method in ("umap", "ours"):
        cluster_labels(fig, axes[method, "clusters"], medians[method], cluster_names, counts)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "reddit_partisan.png", dpi=220)
    save_pdf(fig, OUTPUT / "reddit_partisan.pdf", PDF_DPI_LARGE)
    plt.close(fig)
    print("Wrote", OUTPUT / "reddit_partisan.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("steps", nargs="*", choices=["fit", "figure"], help="default: both")
    for step in parser.parse_args().steps or ["fit", "figure"]:
        dict(fit=fit, figure=figure)[step]()


if __name__ == "__main__":
    main()
