"""arXiv papers with the published text embeddings of their titles and abstracts (Hugging Face: lmcinnes/arxiv_ml).

Every paper of the dataset at a pinned revision, 281,816 in all; time is the date the paper was created.

    python -m pipeline.datasets.arxiv
"""

import datetime as dt
from pathlib import Path

import numpy as np

from .common import download, fetch_json, save_dataset, sha256

DATASET = "lmcinnes/arxiv_ml"
REVISION = "461236de68f31a73a26daebc989edcc23ff8d706"


def main():
    import pyarrow.parquet as parquet
    # The files are read from the repository itself: the host's parquet export of this dataset stops after five of the eight files.
    raw = Path("data/raw/arxiv")
    repository, _ = fetch_json(f"https://huggingface.co/api/datasets/{DATASET}/revision/{REVISION}")
    names = sorted(entry["rfilename"] for entry in repository["siblings"] if entry["rfilename"].startswith("data/train-") and entry["rfilename"].endswith(".parquet"))
    if len(names) != int(names[0].split("-of-")[1][:5]):
        raise ValueError(f"Expected every part of the train split, found {len(names)}")
    urls = [f"https://huggingface.co/datasets/{DATASET}/resolve/{repository['sha']}/{name}" for name in names]
    files = [download(url, raw / f"{i:04d}.parquet") for i, url in enumerate(urls)]
    table = {key: [] for key in ("arxiv_id", "embedding", "date_created", "categories", "title")}
    for path in files:
        part = parquet.read_table(path, columns=list(table))
        for key in table:
            table[key].extend(part[key].to_pylist() if key != "embedding" else [np.asarray(part[key].to_numpy(zero_copy_only=False).tolist(), dtype=np.float32)])
    features = np.concatenate(table["embedding"])
    if len(set(table["arxiv_id"])) != len(features):
        raise ValueError("Duplicate papers")
    dates = [value if isinstance(value, dt.datetime) else dt.datetime.fromisoformat(str(value)) for value in table["date_created"]]
    years = np.array([date.year + (date.timetuple().tm_yday - 1) / 365.25 for date in dates])
    save_dataset(Path("data/processed/arxiv"), dict(X=features, time=years, label=np.array([value.split()[0] for value in table["categories"]]),
        entity_id=np.array(table["arxiv_id"]), title=np.array([value.strip() for value in table["title"]])), dict(
        dataset=DATASET, source="https://huggingface.co/datasets/" + DATASET, repository_revision=repository["sha"], source_urls=urls,
        raw_sha256={str(path): sha256(path) for path in files}, selection=f"All rows of all {len(files)} files of the train split, from the repository at the pinned revision",
        features="published 768-dimensional title/abstract embeddings", time_column="date_created as fractional year",
        label_column="first listed category", labels_used_for_training=False, time_in_features=False))


if __name__ == "__main__":
    main()
