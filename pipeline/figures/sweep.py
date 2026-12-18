"""The parameter sweep: our map of the WikiArt paintings for three neighbour counts and four temporal weights.

Twelve fits of our method on all paintings: 10, 20 and 50 neighbours (rows) by a temporal weight of 0, 0.05, 0.2
and 1 (columns), everything else at its default. All panels share their limits and are stretched to the panel;
each has its time grid and, underneath, three of the scores of ``pipeline.evaluate``: time R², neighbour recall
and the global distance correlation. Fits and scores are kept in ``runs/sweep`` and reused on the next call.

    python -m pipeline.figures.sweep
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from temporal_umap.grid import build_grid, draw_grid

from ..config import RUNS, SEED, load
from ..evaluate import score_dataset
from . import style
from .comparison import TIME_LINES

DATASET = "wikiart"
SWEEP = RUNS / "sweep"
NEIGHBORS, WEIGHTS = [10, 20, 50], [0, .05, .2, 1]
SCORES = [("target_r2", "Time R²"), ("recall_15", "NN recall"), ("distance_spearman", "Global ρ")]


def name(neighbors, weight):
    return f"k_{neighbors:g}_lambda_{weight:g}"


def fit(data):
    """The twelve layouts {name: (N, 2)}, fitted where not yet saved."""
    from temporal_umap import TemporalUMAP
    SWEEP.mkdir(parents=True, exist_ok=True)
    layouts = {}
    for neighbors in NEIGHBORS:
        for weight in WEIGHTS:
            path = SWEEP / f"{name(neighbors, weight)}.npz"
            if not path.exists():
                model = TemporalUMAP(n_neighbors=neighbors, temporal_weight=weight, random_state=SEED)
                np.savez_compressed(path, layout=model.fit_transform(data["X"], data["time"]).astype(np.float32))
                print(f"Fitted {path.stem}", flush=True)
            with np.load(path) as saved:
                layouts[path.stem] = saved["layout"]
    return layouts


def scores(layouts):
    """{name: {score: value}} of the twelve layouts, computed as for the tables."""
    path = SWEEP / "scores.json"
    if not path.exists():
        path.write_text(json.dumps(score_dataset(DATASET, layouts), indent=2) + "\n")
    return json.loads(path.read_text())


def sweep():
    style.paper_style()
    data = load(DATASET)
    layouts = fit(data)
    values = scores(layouts)
    time, labels = data["time"], data["label"].astype(str)
    labels[np.isin(labels, ["None", "Other"])] = "NA"
    colors, handles = style.label_colors(labels)
    order = np.random.default_rng(0).permutation(len(time))
    everything = np.concatenate(list(layouts.values()))
    low, high = everything.min(0), everything.max(0)
    pad = (high - low) * .05
    fig, axes = plt.subplots(len(NEIGHBORS), len(WEIGHTS), figsize=(style.PAPER_WIDTH, 6.9), squeeze=False)
    fig.subplots_adjust(left=.065, right=.985, top=.925, bottom=.15, hspace=.42, wspace=.13)
    for row, neighbors in enumerate(NEIGHBORS):
        for col, weight in enumerate(WEIGHTS):
            ax, z = axes[row, col], layouts[name(neighbors, weight)]
            style.scatter(ax, z[order], colors[order], size=.12)
            style.map_style(ax)
            ax.grid(False)
            ax.set_aspect("auto")
            ax.set(xlim=(low[0] - pad[0], high[0] + pad[0]), ylim=(low[1] - pad[1], high[1] + pad[1]))
            draw_grid(ax, build_grid(z, time, values=TIME_LINES[DATASET]["values"])[0], max_labels=3, label_size=7)
            style.corner_axes(ax, "Time", "UMAP Y")
            if row == 0:
                ax.set_title(f"λ = {weight:g}", fontsize=9, weight="bold", pad=20)
            if col == 0:
                ax.set_ylabel(f"k = {neighbors:g}", fontsize=8.5, weight="bold", labelpad=7)
            # Three scores side by side under the panel: a small grey name and the value in bold below it.
            for x, (key, heading) in zip((.2, .5, .8), SCORES):
                common = dict(xycoords="axes fraction", textcoords="offset points", annotation_clip=False, va="top", ha="center")
                ax.annotate(heading, (x, 0), xytext=(0, -13), fontsize=5.8, color=".4", **common)
                ax.annotate(f"{values[name(neighbors, weight)][key]:.2f}", (x, 0), xytext=(0, -21), fontsize=7.6, weight="bold", color=".1", **common)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .012), ncol=5, frameon=False, fontsize=7.2, columnspacing=1, handletextpad=.4)
    style.save(fig, "sweep/sweep", pdf_dpi=style.PDF_DPI_LARGE)


if __name__ == "__main__":
    sweep()
