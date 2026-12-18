"""Prepare the IRIS authors' released mouse prenatal-development subset."""

import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA

from .common import download, fetch_json, save_dataset, sha256

SOURCE_COMMIT = "10185871797175921c1c21576ca7b69bfcaaf431"
NOTEBOOK_URL = f"https://raw.githubusercontent.com/BIDS-Xu-Lab/IRIS/{SOURCE_COMMIT}/docs/tutorial-embryo.ipynb"
DATA_URL = "https://osf.io/yd9mf/download"
METADATA_URL = "https://api.osf.io/v2/files/yd9mf/"


def format_day(value):
    """The author's tutorial mapping, with no jitter or temporal resampling."""
    if value == "P0000":
        return 19.
    if value == "E0800-E0850":
        return 8.
    if not re.fullmatch(r"E\d{4}(?:\.\d+)?", value):
        raise ValueError(f"Unrecognized mouse developmental day: {value}")
    return float(value[1:]) / 100


def read_annotation(group, key):
    """Read a string column or categorical column from the AnnData HDF5 schema."""
    node = group[key]
    if isinstance(node, h5py.Dataset):
        return node.asstr()[:].astype(str) if node.dtype.kind in ("O", "S", "U") else node[:]
    if "categories" not in node or "codes" not in node:
        raise ValueError(f"Unsupported AnnData annotation encoding: {key}")
    categories = read_annotation(node, "categories")
    codes = np.asarray(node["codes"], dtype=int)
    if np.any(codes < -1) or np.any(codes >= len(categories)):
        raise ValueError(f"Invalid categorical annotation codes: {key}")
    # Use Python strings before constructing the array so missing values do not
    # truncate to a short category's fixed-width dtype.
    return np.array(["Unassigned" if code == -1 else str(categories[code]) for code in codes])


def read_expression(node, selected):
    if isinstance(node, h5py.Dataset):
        return np.asarray(node[selected], dtype=np.float32)
    encoding = node.attrs.get("encoding-type")
    if isinstance(encoding, bytes):
        encoding = encoding.decode()
    cls = {"csr_matrix": sparse.csr_matrix, "csc_matrix": sparse.csc_matrix}.get(encoding)
    if cls is None:
        raise ValueError(f"Unsupported AnnData expression encoding: {encoding}")
    matrix = cls((node["data"][:], node["indices"][:], node["indptr"][:]), shape=tuple(node.attrs["shape"]))
    return matrix[selected].tocsr().astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=None, help="draw a random sample of this many cells (default: all released cells, as in the paper)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--components", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("data/processed/iris_mouse"))
    args = parser.parse_args()
    if args.components < 1:
        raise ValueError("Need at least one PCA component")
    raw = Path("data/raw/iris_mouse")
    raw.mkdir(parents=True, exist_ok=True)
    metadata, _ = fetch_json(METADATA_URL)
    (raw / "osf_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    path = download(DATA_URL, raw / "qiu-29k_subset.h5ad")
    expected = metadata["data"]["attributes"]["extra"]["hashes"]["sha256"]
    if sha256(path) != expected:
        raise ValueError("Mouse input does not match the published OSF SHA256")
    download(NOTEBOOK_URL, raw / "tutorial-embryo-source.ipynb")
    with h5py.File(path, "r") as file:
        obs = file["obs"]
        days = read_annotation(obs, "author_day")
        labels = read_annotation(obs, "author_major_cell_cluster")
        cell_types = read_annotation(obs, "author_cell_type")
        index_key = obs.attrs.get("_index", "_index")
        if isinstance(index_key, bytes):
            index_key = index_key.decode()
        identities = read_annotation(obs, index_key)
        time = np.array([format_day(day) for day in days])
        if len(identities) != len(np.unique(identities)):
            raise ValueError("Released mouse cell identities are not unique")
        samples = len(time) if args.samples is None else args.samples
        if not args.components < samples <= len(time):
            raise ValueError("Need more cells than PCA components and no more than the source provides")
        selected = np.sort(np.random.default_rng(args.seed).choice(len(time), samples, replace=False))
        expression = read_expression(file["X"], selected)
    if expression.shape[0] != len(selected) or not np.isfinite(expression.data if sparse.issparse(expression) else expression).all():
        raise ValueError("Invalid mouse expression matrix")
    print(f"Selected {len(selected):,} of {len(time):,} cells; centered PCA on {expression.shape}", flush=True)
    # Sparse-aware, centered PCA avoids materializing the cell-by-gene matrix.
    pca = PCA(n_components=args.components, svd_solver="arpack", tol=1e-5, random_state=args.seed)
    features = pca.fit_transform(expression).astype(np.float32)
    save_dataset(args.output, dict(X=features, time=time[selected], label=labels[selected],
        entity_id=identities[selected], source_row=selected, author_day=days[selected],
        cell_type=cell_types[selected]), dict(dataset="Qiu et al. mouse prenatal development; IRIS released subset",
        doi="10.1038/s41586-024-07069-w", source_url=DATA_URL, source_metadata_url=METADATA_URL,
        source_commit=SOURCE_COMMIT, notebook_url=NOTEBOOK_URL, raw_sha256=expected,
        released_cells=len(time), seed=args.seed, selection="Seeded uniform cells without replacement; no label stratification",
        time_column="author_day", time_semantics="Developmental sampling stage; E0800-E0850 mapped to 8.0 and birth P0000 mapped to 19.0 as in the IRIS tutorial. No jitter or temporal resampling.",
        label_column="author_major_cell_cluster", labels_used_for_training=False,
        preprocessing=f"Author-released normalized expression, centered {args.components}-component PCA fitted on the selected transductive subset. No supplied 2D layouts are used.",
        preparation_sha256=sha256(__file__),
        pca_solver="arpack", pca_tolerance=1e-5, pca_components=args.components,
        pca_variance_explained=float(pca.explained_variance_ratio_.sum()),
        time_resampling=False, distinct_times=len(np.unique(time[selected])),
        source_difference="Subset of the released cells; PCA refitted on our selected cells. The paper's heterogeneous time resampling is disabled to match the common comparison protocol."))
    np.savez_compressed(args.output / "preprocessing.npz", pca_mean=pca.mean_,
                        pca_components=pca.components_, pca_explained_variance_ratio=pca.explained_variance_ratio_)


if __name__ == "__main__":
    main()
