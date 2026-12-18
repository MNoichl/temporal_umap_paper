"""Starting layouts: our method from a spectral, a recursive and a PCA start, on the four datasets of the main text.

x is the time position of every observation in all three starts; only y differs. These are the three settings of
``init`` in ``temporal_umap.TemporalUMAP``: ``spectral``, the start of the method, is the first spectral coordinate
of the neighbour graph; ``pca`` the first principal component of the data; ``recursive`` the direction of largest
spread of umap-learn's recursive initialization (the default start of its new layout pipeline). All three are
brought to the range [0, 10] in the same way. Everything else is the default fit of the method.

Two figures, datasets in rows and starts in columns: the starting layouts, and the maps optimized from them with
three of the scores of ``pipeline.evaluate`` underneath. Fits and scores are kept in ``runs/starts`` and reused on
the next call.

    python -m pipeline.figures.starts
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from temporal_umap.grid import build_grid, draw_grid

from ..config import DATASETS, RUNS, SEED, load
from ..evaluate import score_dataset
from . import style
from .comparison import TIME_LINES, dot, time_lines

STARTS_RUN = RUNS / "starts"
MAIN = ["adrd", "celegans", "mnist_training", "iris_mouse"]
STARTS = {"spectral": "Spectral start (ours)", "recursive": "Recursive start", "pca": "PCA start"}
SCORES = [("target_r2", "Time R²"), ("recall_15", "NN recall"), ("distance_spearman", "Global ρ")]


def fit(dataset, data):
    """{"start_<name>": (N, 2), "fit_<name>": (N, 2)} for the three starts, fitted where not yet saved."""
    path = STARTS_RUN / f"{dataset}.npz"
    if not path.exists():
        from temporal_umap import TemporalUMAP
        saved = {}
        for name in STARTS:
            model = TemporalUMAP(init=name, random_state=SEED).fit(data["X"], data["time"])
            saved[f"start_{name}"], saved[f"fit_{name}"] = model.start_, model.embedding_
        STARTS_RUN.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **saved)
        print(f"Fitted {dataset} from three starts", flush=True)
    with np.load(path) as saved:
        return {key: saved[key] for key in saved.files}


def scores(dataset, layouts):
    """{start: {score: value}} of the three optimized maps, computed as for the tables."""
    path = STARTS_RUN / f"{dataset}_scores.json"
    if not path.exists():
        path.write_text(json.dumps(score_dataset(dataset, {name: layouts[f"fit_{name}"] for name in STARTS}), indent=2) + "\n")
    return json.loads(path.read_text())


def start_lines(ax, x, time, values, gap=.14):
    """Time lines of a starting layout, where x is the time position itself: straight lines, named where there is room."""
    order = np.argsort(time)
    positions = np.interp(values, time[order], x[order])
    last = -np.inf
    for value, position in zip(values, positions):
        ax.axvline(position, color=".78", linewidth=.35, zorder=0)
        if position - last >= gap * np.ptp(x):
            ax.annotate(f"{value:g}", (position, 1), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points",
                        fontsize=6.5, color=".4", ha="center", va="bottom")
            last = position


def grid(kind):
    """`kind` is "start" (the starting layouts) or "fit" (the maps optimized from them)."""
    style.paper_style()
    final = kind == "fit"
    fig, axes = plt.subplots(len(MAIN), len(STARTS), figsize=(style.PAPER_WIDTH, 7.6 if final else 6.6))
    fig.subplots_adjust(left=.07, right=.99, top=.94, bottom=.045 if final else .015, hspace=.42 if final else .2, wspace=.09)
    for row, dataset in enumerate(MAIN):
        data = load(dataset)
        layouts = fit(dataset, data)
        values = scores(dataset, layouts) if final else None
        time, labels = data["time"], data["label"].astype(str)
        labels[np.isin(labels, ["None", "Other", "nan"])] = "NA"
        colors, _ = style.label_colors(labels)
        order = np.random.default_rng(0).permutation(len(time))
        lines = time_lines(time, **TIME_LINES[dataset])
        for col, (name, heading) in enumerate(STARTS.items()):
            ax, z = axes[row, col], layouts[f"{kind}_{name}"]
            style.scatter(ax, z[order], colors[order], size=dot(len(z), .5))
            style.map_style(ax)
            ax.grid(False)
            ax.set_aspect("auto")
            low, high = z.min(0), z.max(0)
            pad = (high - low) * .05
            ax.set(xlim=(low[0] - pad[0], high[0] + pad[0]), ylim=(low[1] - pad[1], high[1] + pad[1]))
            if final:
                draw_grid(ax, build_grid(z, time, values=lines)[0], max_labels=3, label_size=6.5)
            else:
                start_lines(ax, z[:, 0], time, lines)
            style.corner_axes(ax, "Time", "UMAP Y" if final else "Start Y", fontsize=6.5)
            if row == 0:
                ax.set_title(heading, fontsize=9, weight="bold", pad=16)
            if col == 0:
                ax.set_ylabel(DATASETS[dataset]["title"], fontsize=8, weight="bold", labelpad=16)
            if final:  # three scores side by side under the panel: a small grey name and the value in bold below it
                for x, (key, label) in zip((.2, .5, .8), SCORES):
                    common = dict(xycoords="axes fraction", textcoords="offset points", annotation_clip=False, va="top", ha="center")
                    ax.annotate(label, (x, 0), xytext=(0, -12), fontsize=5.8, color=".4", **common)
                    ax.annotate(f"{values[name][key]:.2f}", (x, 0), xytext=(0, -20), fontsize=7.6, weight="bold", color=".1", **common)
    style.save(fig, f"starts/{'final_maps' if final else 'starting_layouts'}", pdf_dpi=style.PDF_DPI_LARGE)


def main():
    for kind in ("start", "fit"):
        grid(kind)


if __name__ == "__main__":
    main()
