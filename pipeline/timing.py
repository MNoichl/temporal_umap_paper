"""Block 2b: wall-clock time of stock UMAP and of our method on datasets of several sizes, on this machine.

All fits use the paper's settings (20 neighbours, 500 epochs, the same seed). Stock UMAP is timed three times: as
the library comes (its classic layout pipeline with a spectral start; the baseline of the comparisons), with its
new layout pipeline and that pipeline's default start, and with the new pipeline and a spectral start. Ours is the
package ``temporal-umap``, which builds on the new pipeline. The three stages of every fit (neighbour graph,
starting layout, layout optimization) are timed separately as well. One small fit of each kind is run first and
discarded, so that compilation is not counted. Every fit is repeated and the median is reported, together with
the processor time relative to the wall-clock time (the number of cores in use on average).

Run it on an otherwise idle machine:

    python -m pipeline.timing
"""

import argparse
import csv
import json
import platform
import time as clock

import numpy as np

from .config import DATA, RUNS, SEED

OUTPUT = RUNS / "timing"
# name: (prepared dataset, number of observations or None for all). WikiArt subsamples give the scaling curve.
CASES = {
    **{f"WikiArt, {size:,}": ("wikiart", size) for size in (2000, 5000, 10000, 20000, 40000)},
    "WikiArt, 76,536 (all)": ("wikiart", None),
    "Alzheimer's literature, 17,518": ("adrd", None),
    "Mouse prenatal, 28,604": ("iris_mouse", None),
    "C. elegans, 86,024": ("celegans", None),
    "Go openings, 118,193": ("go_history", None),
    "MNIST training, 120,000": ("mnist_training", None),
    "arXiv, 281,816": ("arxiv", None),
}
STAGES = ("graph", "start", "layout")


def measure(run, repeats):
    """Median wall-clock seconds, cores in use on average and the stage times that `run` returns, over `repeats` runs."""
    walls, cores, stages = [], [], []
    for _ in range(repeats):
        wall, cpu = clock.perf_counter(), clock.process_time()
        stages.append(run())
        walls.append(clock.perf_counter() - wall)
        cores.append((clock.process_time() - cpu) / walls[-1])
    return dict(seconds=float(np.median(walls)), cores=float(np.median(cores)),
                **{f"{stage}_seconds": float(np.median([found[stage] for found in stages])) for stage in STAGES})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    import numba
    import temporal_umap
    import temporal_umap._estimator as estimator
    import umap
    import umap.umap_ as core
    spent = {}

    def timed(name, function):
        def wrapper(*positional, **named):
            started = clock.perf_counter()
            result = function(*positional, **named)
            spent[name] = spent.get(name, 0) + clock.perf_counter() - started
            return result
        return wrapper

    # The stages are timed from outside, by wrapping the functions that carry them out; the fits are unchanged.
    # Stock UMAP: the embedding call and, inside it, the start; the graph is the rest of the fit.
    core.simplicial_set_embedding = timed("embedding", core.simplicial_set_embedding)
    core.spectral_layout = timed("start", core.spectral_layout)
    core.recursive_init = timed("start", core.recursive_init)
    estimator.starting_layout = timed("start", estimator.starting_layout)
    estimator.optimize = timed("layout", estimator.optimize)

    def stock(X, classic=False, spectral=False):
        spent.clear()
        started = clock.perf_counter()
        umap.UMAP(n_neighbors=20, n_epochs=500, random_state=SEED, compatibility_layout=classic, **(dict(init="spectral") if spectral else {})).fit_transform(X)
        total, start = clock.perf_counter() - started, spent.get("start", 0.)
        return dict(graph=total - spent["embedding"], start=start, layout=spent["embedding"] - start)

    def ours(X, time):
        spent.clear()
        started = clock.perf_counter()
        temporal_umap.TemporalUMAP(random_state=SEED).fit(X, time)
        return dict(graph=clock.perf_counter() - started - spent["start"] - spent["layout"], start=spent["start"], layout=spent["layout"])

    rows = []
    for name, (dataset, size) in CASES.items():
        with np.load(DATA / dataset / "dataset.npz") as data:
            X, time = data["X"], data["time"]
        if size is not None:
            chosen = np.sort(np.random.default_rng(0).choice(len(X), size, replace=False))
            X, time = X[chosen], time[chosen]
        if not rows:  # compile everything once on the first, small case
            stock(X), stock(X, spectral=True), stock(X, classic=True), ours(X, time)
        fits = dict(ours=measure(lambda: ours(X, time), args.repeats), umap=measure(lambda: stock(X), args.repeats),
                    umap_spectral=measure(lambda: stock(X, spectral=True), args.repeats), umap_classic=measure(lambda: stock(X, classic=True), args.repeats))
        rows.append(dict(dataset=name, observations=len(X), features=X.shape[1], **{f"{fit}_{key}": value for fit, found in fits.items() for key, value in found.items()}))
        print({key: round(value, 2) if isinstance(value, float) else value for key, value in rows[-1].items()}, flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "timing.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(machine=dict(processor=platform.processor(), machine=platform.machine(), system=f"{platform.system()} {platform.release()}", cores=numba.config.NUMBA_DEFAULT_NUM_THREADS),
                  python=platform.python_version(), umap_learn=umap.__version__, temporal_umap=temporal_umap.__version__, numba=numba.__version__,
                  numba_threads=numba.get_num_threads(), repeats=args.repeats, seed=SEED,
                  columns="ours: temporal-umap; umap: new layout pipeline, default start; umap_spectral: new pipeline, spectral start; umap_classic: library defaults",
                  statistic="median over repeats; compilation excluded by a discarded first fit")
    (OUTPUT / "timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {OUTPUT / 'timing.csv'}")


if __name__ == "__main__":
    main()
