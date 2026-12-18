"""Block 3: score every fitted layout. The same six scores for every method, computed from the saved coordinates.

Structure, against the high-dimensional features:
  recall_15            share of a point's 15 nearest feature neighbours that are among its 15 nearest on the map
  trustworthiness_15   whether the map's neighbours are also near in feature space (1 is best)
  temporal_recall_15   as recall, with the feature neighbours taken only from points close in time
                       (within 0.1 of the time rank)
  distance_spearman    rank correlation of feature distances and map distances over 200,000 random pairs
Readouts from the map, five folds:
  knn_accuracy         accuracy of a 15-nearest-neighbour classifier of the class label on the map
  target_r2            time R²: how well a support vector regression with a degree-2 polynomial kernel predicts
                       time from the two map coordinates

Recall and trustworthiness use 1,024 random query points against all points. Queries, pairs and folds are drawn
with one fixed seed and are the same for every method. The support vector regression of a fold is trained on at
most 15,000 random rows of the training fold (its cost grows faster than quadratically) and tested on the whole
test fold.

    python -m pipeline.evaluate
"""

import argparse
import csv
import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import accuracy_score, r2_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVR

from .config import FITS, METHODS, SCORED, SCORES, SEED, load

QUERIES, PAIRS, K, WINDOW, FOLDS, SVR_ROWS = 1024, 200_000, 15, .1, 5, 15_000


def sample_plan(n):
    """Query rows for the neighbour scores and the two ends of the pairs for the distance correlation."""
    query_rng, pair_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    queries = np.arange(n) if n <= QUERIES else np.sort(query_rng.choice(n, QUERIES, replace=False))
    if n * (n - 1) // 2 <= PAIRS:
        left, right = np.triu_indices(n, k=1)
    else:
        left = pair_rng.integers(0, n, PAIRS)
        right = (left + pair_rng.integers(1, n, PAIRS)) % n
    return queries, left, right


def entity_folds(entity_id):
    """Folds that keep all observations of one entity together."""
    entities, inverse = np.unique(entity_id, return_inverse=True)
    shuffled = np.random.default_rng(SEED).permutation(len(entities))
    assignment = np.empty(len(entities), dtype=np.int16)
    for fold, members in enumerate(np.array_split(shuffled, FOLDS)):
        assignment[members] = fold
    return assignment[inverse]


def pair_distances(X, left, right):
    result = np.empty(len(left), dtype=np.float64)
    for start in range(0, len(left), 8192):
        rows = slice(start, start + 8192)
        delta = X[left[rows]].astype(np.float64) - X[right[rows]].astype(np.float64)
        result[rows] = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    return result


def reference_neighbors(X, time, queries):
    """For every query: its K nearest feature neighbours, the K nearest among points close in time, and the
    feature-distance rank of every other point. Ties go to the lower row index."""
    X = np.asarray(X, dtype=np.float64)
    ranks = (rankdata(np.asarray(time, dtype=np.float64), method="average") - .5) / len(X)
    rows = np.arange(len(queries))
    distances = cdist(X[queries], X, metric="sqeuclidean")
    distances[rows, queries] = np.inf
    order = np.argsort(distances, axis=1, kind="stable")
    feature_ranks = np.empty(order.shape, dtype=np.int32)
    feature_ranks[rows[:, None], order] = np.arange(1, len(X) + 1)
    feature_ranks[rows, queries] = 0
    eligible = np.abs(ranks[queries, None] - ranks[None, :]) <= WINDOW
    eligible[rows, queries] = False
    if np.any(eligible.sum(1) < K):
        raise ValueError("A query has fewer than K points close in time")
    temporal = np.stack([row[mask[row]][:K] for row, mask in zip(order, eligible)])
    return dict(queries=queries, neighbors=order[:, :K], temporal=temporal, feature_ranks=feature_ranks)


def neighborhood_scores(z, reference):
    z = np.asarray(z, dtype=np.float64)
    q, n = reference["queries"], len(z)
    rows = np.arange(len(q))
    distances = cdist(z[q], z, metric="sqeuclidean")
    distances[rows, q] = np.inf
    neighbors = np.argsort(distances, axis=1, kind="stable")[:, :K]
    recall = (neighbors[:, :, None] == reference["neighbors"][:, None, :]).any(2).mean(1)
    temporal = (neighbors[:, :, None] == reference["temporal"][:, None, :]).any(2).mean(1)
    penalties = np.maximum(reference["feature_ranks"][rows[:, None], neighbors] - K, 0).sum(1)
    trust = 1 - 2 * penalties / (K * (2 * n - 3 * K - 1))
    return dict(recall_15=float(recall.mean()), trustworthiness_15=float(trust.mean()), temporal_recall_15=float(temporal.mean()))


def readouts(z, time, labels, folds, labelled):
    """Class accuracy and time R², each the mean over the folds. The map is centred and scaled, and time
    standardized, on the training fold only. Unlabelled points are left out of the classification alone."""
    z, time = np.asarray(z, dtype=float), np.asarray(time, dtype=float)
    accuracy, r2 = [], []
    for fold in np.unique(folds):
        test, train = folds == fold, folds != fold
        center = z[train].mean(0)
        xy = (z - center) / (np.sqrt(np.mean(np.sum((z[train] - center) ** 2, axis=1))) or 1.)
        classifier = KNeighborsClassifier(n_neighbors=K, weights="uniform", algorithm="kd_tree").fit(xy[train & labelled], labels[train & labelled])
        accuracy.append(accuracy_score(labels[test & labelled], classifier.predict(xy[test & labelled])))
        mean, std = time[train].mean(), time[train].std()
        fitted, target = xy[train], (time[train] - mean) / std
        if len(fitted) > SVR_ROWS:
            chosen = np.sort(np.random.default_rng(SEED).choice(len(fitted), SVR_ROWS, replace=False))
            fitted, target = fitted[chosen], target[chosen]
        model = SVR(kernel="poly", degree=2, gamma=1., coef0=1., C=1., epsilon=.1, cache_size=256).fit(fitted, target)
        r2.append(r2_score(time[test], model.predict(xy[test]) * std + mean))
    return dict(knn_accuracy=float(np.mean(accuracy)), target_r2=float(np.mean(r2)))


def score_dataset(dataset, layouts):
    """{method: scores} for the layouts {method: (N, 2)} of one dataset."""
    data = load(dataset)
    X, time, labels = data["X"], data["time"], data["label"].astype(str)
    queries, left, right = sample_plan(len(X))
    folds = entity_folds(data["entity_id"])
    reference = reference_neighbors(X, time, queries)
    distances = pair_distances(X, left, right)
    labelled = labels != "NA" if dataset == "celegans" else np.ones(len(labels), bool)  # cells without an assigned type
    scores = {}
    for method, z in layouts.items():
        scores[method] = dict(**neighborhood_scores(z, reference),
                              distance_spearman=float(spearmanr(distances, pair_distances(z, left, right)).statistic),
                              **readouts(z, time, labels, folds, labelled))
        print(dataset, method, {key: round(value, 3) for key, value in scores[method].items()}, flush=True)
    return scores


def read_scores():
    """{(dataset, method): {score: value}} as written by this block."""
    with open(SCORES / "scores.csv") as handle:
        return {(row["dataset"], row["method"]): {key: float(value) for key, value in row.items() if key not in ("dataset", "method")}
                for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=SCORED, choices=SCORED)
    args = parser.parse_args()
    SCORES.mkdir(parents=True, exist_ok=True)
    saved = SCORES / "scores.json"
    rows = json.loads(saved.read_text()) if saved.exists() else []
    for dataset in args.datasets:
        missing = [method for method in METHODS if not (FITS / dataset / f"{METHODS[method]}.npz").exists()]
        if missing:
            raise FileNotFoundError(f"{dataset}: not fitted: {', '.join(missing)}")
        todo = [method for method in METHODS if not any(row["dataset"] == dataset and row["method"] == method for row in rows)]
        if not todo:
            continue
        layouts = {}
        for method in todo:
            with np.load(FITS / dataset / f"{METHODS[method]}.npz") as fit:
                layouts[method] = fit["layout"]
        for method, scores in score_dataset(dataset, layouts).items():
            seconds = json.loads((FITS / dataset / f"{METHODS[method]}.json").read_text())["seconds"]
            rows.append(dict(dataset=dataset, method=method, **scores, seconds=seconds))
        saved.write_text(json.dumps(rows, indent=2) + "\n")
    order = {(dataset, method): index for index, (dataset, method) in enumerate((d, m) for d in SCORED for m in METHODS)}
    rows.sort(key=lambda row: order[row["dataset"], row["method"]])
    with open(SCORES / "scores.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {SCORES / 'scores.csv'} ({len(rows)} layouts)")


if __name__ == "__main__":
    main()
