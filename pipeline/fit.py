"""Block 2: fit every method on every dataset at its full size, and time each fit.

Ordinary UMAP, 1D UMAP + time and 1D Aligned UMAP + time are umap-learn 0.6.0 with its defaults; openTSNE and
PHATE run with their defaults; ours is the package ``temporal-umap`` with its defaults. A small warm-up fit of each
method takes compilation out of the recorded times. IRIS needs its own environment and is fitted by
``pipeline.fit_iris``.

    python -m pipeline.fit                                   # everything that is not fitted yet
    python -m pipeline.fit --datasets adrd --methods Ours UMAP
"""

import argparse
import json
import os
import time as clock

import numpy as np

from .config import DATASETS, FITS, METHODS, SEED, load

UMAP_SETTINGS = dict(n_neighbors=20, min_dist=.1, metric="euclidean", random_state=SEED)
EPOCHS = 500


def time_ranks(time, spread=False):
    """Rank of every time stamp in (0, 1); tied times share one rank. With `spread`, tied observations are instead
    placed at random within the share of the ranks that their time stamp holds: used for drawing only, so that
    they do not pile up in one vertical line."""
    values, inverse, counts = np.unique(time, return_inverse=True, return_counts=True)
    within = np.random.default_rng(SEED).uniform(size=len(time)) if spread else .5
    return ((np.cumsum(counts) - counts)[inverse] + within * counts[inverse]) / len(time)


def composite(time, y, spread=False):
    """A layout from a one-dimensional embedding: time rank on x, the embedding on y, both with standard deviation 5."""
    ranks, tied = time_ranks(time, spread), time_ranks(time)
    return np.column_stack([(ranks - tied.mean()) / tied.std() * 5, (y - y.mean()) / y.std() * 5])


WINDOWS, WINDOW_STEPS = 10, 8 / 3  # ten windows, each 8/3 steps wide: 62.5% shared with the next, as in the library's example


def temporal_windows(time, entities):
    """Rows of each slice for Aligned UMAP and the relations between consecutive slices, as the library's
    documentation builds them. Where entities repeat (MNIST), the slices are the distinct times and the relations
    join the same entity. Otherwise the slices are overlapping windows over the observations in time order, and the
    relations join each shared observation to itself."""
    if len(np.unique(entities)) < len(entities):
        slices = [np.flatnonzero(time == value) for value in np.unique(time)]
        if any(len(np.unique(entities[rows])) != len(rows) for rows in slices):
            raise ValueError("Repeated entities need one observation per entity in each slice")
        keys, rule = [entities[rows] for rows in slices], "the same entity at consecutive times"
    else:
        order = np.argsort(time, kind="stable")
        step = len(time) / (WINDOWS - 1 + WINDOW_STEPS)
        slices = [order[round(k * step):round((k + WINDOW_STEPS) * step)] for k in range(WINDOWS)]
        keys, rule = slices, "the observations that consecutive windows share"
    relations = []
    for left, right in zip(keys[:-1], keys[1:]):
        lookup = {value: index for index, value in enumerate(right.tolist())}
        relations.append({index: lookup[value] for index, value in enumerate(left.tolist()) if value in lookup})
        if not relations[-1]:
            raise ValueError("No matches between neighbouring slices")
    return slices, relations, rule


def fit_umap(data):
    import umap
    return umap.UMAP(n_components=2, n_epochs=EPOCHS, **UMAP_SETTINGS).fit_transform(data["X"]), dict(
        implementation=f"umap-learn {umap.__version__}, library defaults", n_epochs=EPOCHS)


def fit_umap_1d(data):
    import umap
    y = umap.UMAP(n_components=1, n_epochs=EPOCHS, **UMAP_SETTINGS).fit_transform(data["X"])[:, 0]
    return composite(data["time"], y), dict(implementation=f"umap-learn {umap.__version__}, library defaults", n_epochs=EPOCHS,
                                            composition="time rank on x, 1D embedding on y, each with SD 5")


def fit_aligned(data):
    import umap
    X, time, entities = data["X"], data["time"], data["entity_id"]
    slices, relations, rule = temporal_windows(time, entities)
    model = umap.AlignedUMAP(n_components=1, **UMAP_SETTINGS)  # the library's defaults for epochs and alignment
    model.fit([X[rows] for rows in slices], relations=relations)
    y, best = np.empty(len(X)), np.full(len(X), np.inf)
    for rows, z in zip(slices, model.embeddings_):  # an observation in several windows takes its place from the one it is most central in
        off = np.abs(np.arange(len(rows)) - (len(rows) - 1) / 2)
        take = off < best[rows]
        y[rows[take]], best[rows[take]] = z[take, 0], off[take]
    return composite(time, y), dict(implementation=f"umap-learn {umap.__version__} AlignedUMAP, library defaults", n_epochs=model.n_epochs if model.n_epochs is not None else "library default",
                                    alignment_regularisation=model.alignment_regularisation, alignment_window_size=model.alignment_window_size,
                                    slices=len(slices), slice_sizes=[len(rows) for rows in slices], relations=rule,
                                    relation_counts=[len(relation) for relation in relations],
                                    composition="time rank on x, aligned 1D embeddings on y, each with SD 5")


def fit_ours(data):
    import temporal_umap
    model = temporal_umap.TemporalUMAP(random_state=SEED)
    return model.fit_transform(data["X"], data["time"]), dict(implementation=f"temporal-umap {temporal_umap.__version__}", **model.get_params())


def fit_opentsne(data):
    from openTSNE import TSNE
    return np.asarray(TSNE(n_components=2, random_state=SEED, n_jobs=-1).fit(data["X"])), dict(implementation="openTSNE, library defaults")


def fit_phate(data):
    import phate
    return phate.PHATE(n_components=2, random_state=SEED, n_jobs=-1, verbose=0).fit_transform(data["X"]), dict(
        implementation=f"phate {phate.__version__}, library defaults")


FITTERS = {"UMAP": fit_umap, "1D UMAP + time": fit_umap_1d, "Aligned UMAP (1D) + time": fit_aligned, "Ours": fit_ours,
           "openTSNE": fit_opentsne, "PHATE": fit_phate}


def save(dataset, method, layout, settings, seconds, **arrays):
    layout = np.asarray(layout, dtype=np.float32)
    if layout.ndim != 2 or layout.shape[1] != 2 or not np.isfinite(layout).all():
        raise ValueError(f"Invalid layout from {method} on {dataset}")
    folder = FITS / dataset
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{METHODS[method]}.npz", layout=layout, **arrays)
    (folder / f"{METHODS[method]}.json").write_text(json.dumps(dict(settings, seconds=seconds, samples=len(layout), threads=os.cpu_count()), indent=2) + "\n")
    print(f"{dataset} ({len(layout):,}) / {method}: {seconds:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--methods", nargs="+", default=list(FITTERS), choices=list(FITTERS))
    args = parser.parse_args()
    warm = {key: value[:3000] for key, value in load("synthetic_tree").items()}
    for method in args.methods:  # compilation and library start-up are not timed
        FITTERS[method](warm)
    for method in args.methods:  # method by method, so that a slow method does not hold up the others
        for dataset in args.datasets:
            if (FITS / dataset / f"{METHODS[method]}.json").exists():
                continue
            data = load(dataset)
            started = clock.monotonic()
            layout, settings = FITTERS[method](data)
            save(dataset, method, layout, settings, clock.monotonic() - started)


if __name__ == "__main__":
    main()
