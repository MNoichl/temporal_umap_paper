"""Original Packer et al. GEO data and a reproducible exploratory PCA subset."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA

from .common import download, save_dataset, sha256

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE126nnn/GSE126954/suppl/"
FILES = ("GSE126954_cell_annotation.csv.gz", "GSE126954_gene_annotation.csv.gz",
         "GSE126954_gene_by_cell_count_matrix.txt.gz")


def subset_matrix(path, columns, expected_cells=None):
    """Stream MatrixMarket coordinates, retaining complete selected cells only."""
    rows, cells, values = [], [], []
    with gzip.open(path, "rb") as stream:
        line = stream.readline()
        if not line.startswith(b"%%MatrixMarket matrix coordinate"):
            raise ValueError("Expected the original coordinate-format GEO matrix")
        line = stream.readline()
        while line.startswith(b"%"):
            line = stream.readline()
        n_genes, n_cells, nnz = map(int, line.split())
        if expected_cells is not None and n_cells != expected_cells:
            raise ValueError("Matrix columns and annotation rows differ")
        if len(np.unique(columns)) != len(columns) or np.any(np.asarray(columns) < 0) or np.any(np.asarray(columns) >= n_cells):
            raise ValueError("Selected cells must be distinct valid matrix columns")
        lookup = np.full(n_cells, -1, dtype=np.int32)
        lookup[columns] = np.arange(len(columns))
        pending, observed = b"", 0
        while block := stream.read(16 * 1024 * 1024):
            block = pending + block
            boundary = block.rfind(b"\n")
            pending = block[boundary + 1:]
            coordinates = np.fromstring(block[:boundary].decode("ascii"), dtype=np.int64, sep=" ").reshape(-1, 3)
            observed += len(coordinates)
            selected = lookup[coordinates[:, 1] - 1]
            keep = selected >= 0
            rows.append(coordinates[keep, 0].astype(np.int32) - 1)
            cells.append(selected[keep])
            values.append(coordinates[keep, 2].astype(np.float32))
        if pending.strip():
            coordinates = np.fromstring(pending.decode("ascii"), dtype=np.int64, sep=" ").reshape(-1, 3)
            observed += len(coordinates)
            selected = lookup[coordinates[:, 1] - 1]
            keep = selected >= 0
            rows.append(coordinates[keep, 0].astype(np.int32) - 1)
            cells.append(selected[keep])
            values.append(coordinates[keep, 2].astype(np.float32))
    if observed != nnz:
        raise ValueError(f"Read {observed} coordinates; matrix declares {nnz}")
    return sparse.coo_matrix((np.concatenate(values), (np.concatenate(cells), np.concatenate(rows))),
                             shape=(len(columns), n_genes)).tocsr()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=None, help="draw a random sample of this many cells (default: all eligible cells, as in the paper)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/processed/celegans"))
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    raw = Path("data/raw/celegans")
    for name in FILES:
        download(BASE + name, raw / name)
    if args.download_only:
        return
    with gzip.open(raw / FILES[0], "rt") as stream:
        annotations = list(csv.DictReader(stream))
    columns = list(annotations[0])
    print("Annotation columns:", columns, flush=True)
    time_column = next(name for name in ("embryo.time", "embryo_time") if name in columns)
    label_column = next(name for name in ("cell.type", "cell_type", "plot_cell_type") if name in columns)
    def numeric(value):
        try:
            return float(value)
        except ValueError:
            return np.nan
    time = np.array([numeric(row[time_column]) for row in annotations])
    eligible = np.flatnonzero(np.isfinite(time))
    quality_column = next((name for name in ("passed_qc", "passed_initial_QC_or_later_whitelisted") if name in columns), None)
    if quality_column:
        eligible = np.array([i for i in eligible if annotations[i][quality_column].lower() in ("true", "1")])
    selected = np.sort(np.random.default_rng(args.seed).choice(eligible, min(args.samples or len(eligible), len(eligible)), replace=False))
    counts = subset_matrix(raw / FILES[2], selected, expected_cells=len(annotations))
    totals = np.asarray(counts.sum(axis=1)).ravel()
    normalized = counts.multiply((1e4 / np.maximum(totals, 1))[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    mean = np.asarray(normalized.mean(axis=0)).ravel()
    variance = np.asarray(normalized.power(2).mean(axis=0)).ravel() - mean ** 2
    genes = np.argsort(variance)[-min(2000, counts.shape[1]):]
    pca = PCA(n_components=min(50, len(selected) - 1), random_state=args.seed)
    features = pca.fit_transform(normalized[:, genes].toarray()).astype(np.float32)
    directory = args.output
    save_dataset(directory, dict(X=features, time=time[selected],
        label=np.array([annotations[i][label_column] or "Unassigned" for i in selected]),
        entity_id=np.array([annotations[i]["cell"] for i in selected]), source_row=selected), dict(
        dataset="Packer et al. C. elegans embryogenesis", doi="10.1126/science.aax1971", accession="GSE126954",
        urls=[BASE + name for name in FILES], raw_sha256={name: sha256(raw / name) for name in FILES},
        seed=args.seed, available_cells=len(annotations), eligible_cells=len(eligible), quality_filter=quality_column,
        time_column=time_column, time_semantics="Estimated embryo age from expression correlation with a bulk reference; not an independently measured clock.",
        label_column=label_column, labels_used_for_training=False,
        preprocessing="Complete selected cells; counts per 10000, log1p, top 2000 genes by sample variance, centered 50-PC projection. Exploratory preprocessing, fitted on the entire transductive subset.",
        pca_variance_explained=float(pca.explained_variance_ratio_.sum()),
    ))
    np.savez_compressed(directory / "preprocessing.npz", gene_indices=genes,
                        pca_mean=pca.mean_, pca_components=pca.components_)


if __name__ == "__main__":
    main()
