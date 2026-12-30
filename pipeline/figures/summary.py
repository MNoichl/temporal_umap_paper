"""The summary figure: how much of UMAP's structure each method keeps, against how well time can be read from its map.

Four panels, one per structure score (neighbour recall, global distance correlation, temporal neighbour recall,
class accuracy). x is a method's score as a share of UMAP's score on the same dataset, y the time R². Small faint
marks are the single datasets, outlined marks the mean of a method over the datasets, and the line joins the
means that no other mean beats on both axes. Drawn from the saved scores of ``pipeline.evaluate``.

    python -m pipeline.figures.summary
"""

import matplotlib.pyplot as plt
import numpy as np

from ..config import METHODS, SCORED
from ..evaluate import read_scores
from . import style

LABELS = {"Aligned UMAP (1D) + time": "1D Aligned UMAP + time", "Ours": "Temporal UMAP (ours)"}
MARKERS = ["o", "P", "X", "^", "v", "s", "D"]
SHADES = [".15", ".15", ".15", ".5", ".5", ".5", style.PALETTE[3]]  # no time axis: dark; time axis: grey; ours: red
PANELS = [("recall_15", "Neighbour recall"), ("distance_spearman", "Global distance ρ"),
          ("temporal_recall_15", "Temporal neighbour recall"), ("knn_accuracy", "Class accuracy")]  # two by two, row by row


def pareto_mask(points):
    """Which of the (x, y) points no other point beats: at least as high on both and higher on one."""
    points = np.asarray(points, dtype=float)
    return np.array([not np.any(np.all(points >= point, axis=1) & np.any(points > point, axis=1)) for point in points])


def summary():
    style.paper_style()
    scores = read_scores()
    methods = list(METHODS)
    datasets = [dataset for dataset in SCORED if all((dataset, method) in scores for method in methods)]
    if len(datasets) < len(SCORED):
        print(f"Not scored yet and left out: {', '.join(dataset for dataset in SCORED if dataset not in datasets)}", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(style.PAPER_WIDTH, 5.6), sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.085, top=.915, wspace=.06, hspace=.3)
    for ax, (key, heading) in zip(axes.flat, PANELS):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=2, labelsize=6.5)
        ax.grid(True, color=".90", lw=.45)
        ax.axvline(1, color=".6", lw=.7, ls=":", zorder=0)
        shares, times = [], []
        for dataset in datasets:
            share = np.array([scores[dataset, method][key] for method in methods]) / scores[dataset, "UMAP"][key]
            time = [scores[dataset, method]["target_r2"] for method in methods]
            for index in range(len(methods)):
                ours = methods[index] == "Ours"
                ax.scatter([share[index]], [time[index]], marker=MARKERS[index], s=(48 if ours else 24) * .6, color=[SHADES[index]] if ours else SHADES[index],
                           edgecolors="white", linewidths=.5, zorder=6 if ours else 4, clip_on=False, alpha=.4)
            shares.append(share)
            times.append(time)
        means = np.column_stack([np.mean(shares, axis=0), np.mean(times, axis=0)])
        frontier = means[pareto_mask(means)]
        ax.plot(*frontier[np.argsort(frontier[:, 0])].T, color=".2", lw=1.2, zorder=7)
        for index, (x, y) in enumerate(means):
            ours = methods[index] == "Ours"
            ax.scatter([x], [y], marker=MARKERS[index], s=70 if ours else 45, color=[SHADES[index]] if ours else SHADES[index], edgecolors=".1", linewidths=.8,
                       zorder=9 if ours else 8)
        ax.set_xlabel(f"{heading}, share of UMAP's  →", fontsize=7.5)
        ax.set_ylim(-.08, 1.04)
        ax.axhline(0, color=".65", lw=.6, zorder=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("Time SVR R²  →", fontsize=7.5)
    fig.legend(handles=[plt.Line2D([], [], marker=marker, color=shade, ls="", markersize=6 if method == "Ours" else 5, label=LABELS.get(method, method))
                        for marker, shade, method in zip(MARKERS, SHADES, methods)],
               loc="upper center", bbox_to_anchor=(.5, 1.), frameon=False, ncol=7, fontsize=7, columnspacing=1., handletextpad=.2)
    fig.text(.985, .94, "Outlined: mean over the datasets. Line: frontier of the means.", ha="right", fontsize=6.5, color=".3")
    style.save(fig, "summary/summary")


if __name__ == "__main__":
    summary()
