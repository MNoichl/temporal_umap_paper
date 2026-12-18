"""A branching random walk in many dimensions, optionally with two branches that rejoin.

In the manner of the artificial tree of the PHATE paper (Moon et al. 2019), but with one shared clock:
a lineage performs a Gaussian random walk over time 0 to 1 and splits into two independent walks at fixed
times (trunk -> A, B at 0.2; A -> A1, A2 at 0.45; B -> B1, B2 at 0.6). With `--merge`, A1 and A2 are a shared
walk plus two Brownian bridges, so they separate at 0.45 and rejoin at 0.8. An observation is a random time,
a random lineage alive at that time, and its position plus independent noise on every feature. With `--width`,
every observation is also shifted by a random amount along one fixed direction, so strands become ribbons.

    python -m pipeline.datasets.synthetic_tree
"""

import argparse
from pathlib import Path

import numpy as np

from .common import save_dataset


def walk(rng, steps, dimensions, start=0.):
    """Random walk whose increments over the whole unit interval would have SD 1 per feature."""
    return start + np.cumsum(rng.standard_normal((steps, dimensions)), 0) / np.sqrt(GRID)


def bridge(rng, steps, dimensions):
    path = np.cumsum(rng.standard_normal((steps, dimensions)), 0) / np.sqrt(GRID)
    return path - np.linspace(0, 1, steps)[:, None] * path[-1]


GRID = 600  # time steps in the unit interval


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--points", type=int, default=36000)
    parser.add_argument("--dimensions", type=int, default=60)
    parser.add_argument("--noise", type=float, default=.3, help="SD of the independent noise on every feature")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--width", type=float, default=0., help="SD of each point's offset along one fixed direction; makes the strands ribbons")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    step = lambda t: int(round(t * GRID))
    paths = {}  # lineage -> (first step, positions)

    def grow(name, parent, begin, end):
        origin = paths[parent][1][-1] if parent else np.zeros(args.dimensions)
        paths[name] = (step(begin), walk(rng, step(end) - step(begin), args.dimensions, origin))

    grow("Trunk", None, 0, .2)
    grow("A", "Trunk", .2, .45)
    grow("B", "Trunk", .2, .6)
    grow("B1", "B", .6, 1)
    grow("B2", "B", .6, 1)
    if args.merge:
        count = step(.8) - step(.45)
        shared = walk(rng, count, args.dimensions, paths["A"][1][-1])
        for name in ("A1", "A2"):
            paths[name] = (step(.45), shared + 1.5 * bridge(rng, count, args.dimensions))
        paths["A rejoined"] = (step(.8), walk(rng, step(1) - step(.8), args.dimensions, shared[-1]))
    else:
        grow("A1", "A", .45, 1)
        grow("A2", "A", .45, 1)
    moments = rng.integers(0, GRID, args.points)
    alive = {moment: [name for name, (first, path) in paths.items() if first <= moment < first + len(path)] for moment in np.unique(moments)}
    label = np.array([alive[moment][rng.integers(len(alive[moment]))] for moment in moments])
    X = np.stack([paths[name][1][moment - paths[name][0]] for name, moment in zip(label, moments)])
    X = (X + args.noise * rng.standard_normal(X.shape)).astype(np.float32)
    time = (moments + rng.uniform(0, 1, args.points)) / GRID
    if args.width:
        # Drawn last, so that the default dataset is unchanged. One unit direction shared by all lineages.
        direction = rng.standard_normal(args.dimensions)
        X += (args.width * rng.standard_normal((args.points, 1)) * direction / np.linalg.norm(direction)).astype(np.float32)
    output = args.output or Path("data/processed") / ("synthetic_tree_merge" if args.merge else "synthetic_tree")
    save_dataset(output, dict(X=X, time=time, label=label, entity_id=np.array([f"point_{i}" for i in range(args.points)])), dict(
        dataset="Simulated branching random walk" + (" with two rejoining branches" if args.merge else ""), seed=args.seed,
        dimensions=args.dimensions, feature_noise_sd=args.noise, ribbon_width_sd=args.width, time_steps=GRID,
        splits="trunk -> A, B at 0.2; A -> A1, A2 at 0.45; B -> B1, B2 at 0.6" + ("; A1 and A2 rejoin at 0.8" if args.merge else ""),
        features="position of the lineage's random walk plus independent Gaussian noise on every feature",
        time_semantics="Simulation time, shared by all lineages.", label="Lineage the point was drawn from.", labels_used_for_training=False))
    print(X.shape, dict(zip(*np.unique(label, return_counts=True))))


if __name__ == "__main__":
    main()
