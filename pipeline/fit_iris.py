"""Block 2, IRIS: fit the IRIS baseline with the authors' implementation (``iris-learn``), in its own environment.

IRIS places every point at a radius given by its time and optimizes the angle. Settings are the authors' defaults,
with their number of iterations (one million per hundred observations). Datasets with at most 50 distinct time
stamps get the authors' time resampling, which turns thin rings into bands. See ``requirements-iris.txt``.

    python -m pipeline.fit_iris
"""

import argparse
import os
import time as clock

import numpy as np

from .config import DATASETS, FITS, load
from .fit import save

DISCRETE = 50  # at most this many distinct time stamps count as discrete time and are resampled
ZETA = .1


def normalized_time(time):
    values = np.asarray(time, dtype=np.float32)  # as the authors' wrapper: float32 before scaling
    return (values - values.min()) / np.ptp(values)


def resample_time(time, seed=0):
    """The authors' ``sample_time='hetero'`` with a fixed seed: each time stamp moves uniformly into the interval
    up to the next distinct one (the last by the mean interval)."""
    time = np.asarray(time, dtype=np.float32)
    unique = np.unique(time)
    width = dict(zip(unique[:-1], np.diff(unique)))
    width[unique[-1]] = float(np.diff(unique).mean())
    return time + np.random.default_rng(seed).uniform(0, 1, len(time)).astype(np.float32) * np.array([width[t] for t in time], dtype=np.float32)


def fit_iris(X, time, resample, threads):
    """Returns the Cartesian layout, the native polar output and the settings."""
    from importlib import metadata
    import IRIS
    if resample:
        time = resample_time(time)
    rho = float(IRIS.get_rho(normalized_time(time)))
    parameters = dict(n_iterations=max(1, len(X) // 100), n_neighbors=32, n_threads=threads, alpha=.1, beta=.95, gamma=128,
                      zeta=ZETA, rho=rho, n_trees=32, n_propagations=3, n_negatives=5, normalize=False)
    polar = np.array(IRIS.fit_transform(X, time, return_polar=True, **parameters), copy=True)
    if polar.shape != (len(X), 2) or not np.isfinite(polar).all():
        raise ValueError("Invalid IRIS output")
    layout = np.column_stack([polar[:, 0] * np.cos(polar[:, 1]), polar[:, 0] * np.sin(polar[:, 1])]) * 100
    expected = 100 * (ZETA + (1 - ZETA) * normalized_time(time) ** np.exp(rho))  # the documented radius for each time
    if np.abs(np.linalg.norm(layout, axis=1) - expected).max() > .002:
        raise ValueError("The IRIS radius does not match its documented time mapping")
    return layout, polar, dict(implementation=f"iris-learn {metadata.version('iris-learn')}", **parameters,
                               time_resampling="authors' 'hetero' rule, fixed seed" if resample else False,
                               note="the library takes no seed; runs are not exactly repeatable")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    args = parser.parse_args()
    warm = load("synthetic_tree")
    fit_iris(warm["X"][:3000], warm["time"][:3000], False, os.cpu_count())
    for dataset in args.datasets:
        if (FITS / dataset / "iris.json").exists():
            continue
        data = load(dataset)
        started = clock.monotonic()
        layout, polar, settings = fit_iris(data["X"], data["time"], len(np.unique(data["time"])) <= DISCRETE, os.cpu_count())
        save(dataset, "IRIS", layout, settings, clock.monotonic() - started, iris_polar=polar)


if __name__ == "__main__":
    main()
