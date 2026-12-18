"""Datasets, methods and folders shared by every block. All paths are relative to the repository root."""

from pathlib import Path

import numpy as np

SEED = 42
DATA = Path("data/processed")   # prepared datasets: DATA/<dataset>/dataset.npz (block 1)
RUNS = Path("runs")             # fits and scores (blocks 2 and 3); not under version control
FITS = RUNS / "fits"            # FITS/<dataset>/<method file>.npz and .json
SCORES = RUNS / "scores"
TABLES = Path("results/tables")
FIGURES = Path("results/figures")

# The datasets, in the order of the tables. The first four are shown in the main text; the branching random walk
# is simulated, serves the schematic and the parameter sweep, and is left out of the scores.
DATASETS = {
    "adrd": dict(title="Alzheimer's literature", time_label="Publication year"),
    "celegans": dict(title="C. elegans", time_label="Age (min)"),
    "mnist_training": dict(title="MNIST CNN training", time_label="Step"),
    "iris_mouse": dict(title="Mouse prenatal (IRIS)", time_label="Embryonic day"),
    "arxiv": dict(title="arXiv text", time_label="Year"),
    "wikiart": dict(title="WikiArt paintings", time_label="Year"),
    "go_history": dict(title="Historical Go openings", time_label="Year"),
    "synthetic_tree": dict(title="Branching random walk", time_label="Time"),
}
SCORED = [name for name in DATASETS if name != "synthetic_tree"]

# The methods and the file names of their fits. The first three have no time axis.
METHODS = {"UMAP": "umap", "openTSNE": "opentsne", "PHATE": "phate", "1D UMAP + time": "umap_1d",
           "Aligned UMAP (1D) + time": "aligned", "IRIS": "iris", "Ours": "ours"}
WITHOUT_TIME_AXIS = ["UMAP", "openTSNE", "PHATE"]
WITH_TIME_AXIS = ["1D UMAP + time", "Aligned UMAP (1D) + time", "IRIS", "Ours"]


def load(dataset):
    """The prepared dataset: features X, time, class label, entity_id (which observations are the same thing at
    different times; all distinct except for MNIST) and, where present, title."""
    with np.load(DATA / dataset / "dataset.npz", allow_pickle=False) as saved:
        return {key: saved[key] for key in ("X", "time", "label", "entity_id", "title") if key in saved.files}


def layout(dataset, method):
    """The fitted coordinates (N, 2) of one method on one dataset."""
    with np.load(FITS / dataset / f"{METHODS[method]}.npz") as saved:
        return saved["layout"]
