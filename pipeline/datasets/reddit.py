"""The Reddit communities of Waller & Anderson (Nature 600, 264-268, 2021; doi:10.1038/s41586-021-04167-x).

10,006 subreddits, each with the authors' 150-dimensional embedding (communities are close if the same users
comment in them), their partisan score (negative: left wing, positive: right wing) and the one of their 30
named clusters it belongs to. The files come from github.com/CSSLab/social-dimensions at a fixed commit and are
checked against their sizes and SHA-256 hashes.

The embeddings are normalised to unit length, as the authors do. The partisan score is the projection of the
normalised embedding on a direction that the authors define by ten pairs of communities; it is recomputed here
and has to agree with the published score. It is therefore a description of the same embedding, not an
independent measurement of politics.

    python -m pipeline.datasets.reddit

Writes data/processed/reddit/dataset.npz with X (10006, 150), score, community (the subreddit's name),
cluster_id and cluster_name.
"""

import csv
import hashlib
import re
import urllib.request
from pathlib import Path

import numpy as np

from ..config import DATA

REPOSITORY = "https://github.com/CSSLab/social-dimensions"
COMMIT = "93a0ac41dfe454e3c71124470a8254ca30cb33a3"
RAW = Path("data/raw/reddit")
# File in the repository: (bytes, SHA-256).
FILES = {
    "data/embedding-metadata.tsv": (1271811, "511f5cb8fbbe2dea56029df5df1144bfd14252a47ea4f9a89de9ed9da315b1a5"),
    "data/embedding-vectors.tsv": (18523000, "c3114b85e95d0daa60e53aab77ab2cd36e82e28011086d2f30ec77f724d08d29"),
    "data/scores.csv": (2940306, "ee36cb5c3850fadb571c57059bc4afe159adaa292be6dfa5aee6947fadd36491"),
    "data/social_dimensions.yaml": (3316, "57ba530dc9d75b9d7312c3fd7755ac534a34c8e3faa4ea085a0bded035b9a99e"),
    "full_code/data/clusterings/reddit_all_numbered.csv": (287329, "1bfd62039b3d1eadf6f4bc179ffc8a9fa52449df14b1930858d4a86078fb48b9"),
}


def download():
    """Fetch the files that are not there yet and check all of them."""
    for name, (size, digest) in FILES.items():
        path = RAW / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"{REPOSITORY.replace('//github.com/', '//raw.githubusercontent.com/')}/{COMMIT}/{name}"
            with urllib.request.urlopen(url, timeout=120) as response:
                content = response.read()
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_bytes(content)
            temporary.replace(path)
        content = path.read_bytes()
        if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"{path} differs from the file the paper used")


def read_table(path, delimiter=","):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def prepare():
    download()
    metadata = read_table(RAW / "data/embedding-metadata.tsv", "\t")
    scores = {row["community"]: row for row in read_table(RAW / "data/scores.csv")}
    clusters = {row["name"]: row for row in read_table(RAW / "full_code/data/clusterings/reddit_all_numbered.csv")}
    names = [row["community"] for row in metadata]
    if len(set(names)) != len(names) or set(names) != set(scores) or set(names) != set(clusters):
        raise ValueError("The embeddings, the scores and the clusters do not list the same communities")
    X = np.loadtxt(RAW / "data/embedding-vectors.tsv", delimiter="\t")
    score = np.array([float(scores[name]["partisan"]) for name in names])
    if X.shape != (10006, 150) or not np.isfinite(X).all() or not np.isfinite(score).all():
        raise ValueError("Unexpected embeddings or scores")
    X = X / np.linalg.norm(X, axis=1, keepdims=True)

    # The published score is recomputed from the authors' definition of the partisan direction: the sum of the
    # differences between the two communities of each pair, normalised.
    definitions = (RAW / "data/social_dimensions.yaml").read_text()
    section = definitions.split("- name: partisan\n", 1)[1].split("- name:", 1)[0]
    pairs = re.findall(r"\[([^,\]]+),\s*([^\]]+)\]", section)
    row = {name: i for i, name in enumerate(names)}
    direction = np.sum([X[row[right]] - X[row[left]] for left, right in pairs], axis=0)
    direction /= np.linalg.norm(direction)
    error = float(np.max(np.abs(X @ direction - score)))
    if error > 1e-7:
        raise ValueError(f"The published partisan scores are not reproduced: largest difference {error}")

    cluster_id = np.array([int(clusters[name]["cluster_id"]) for name in names])
    cluster_name = np.array([clusters[name]["cluster_name"] for name in names])
    if len(np.unique(cluster_id)) != 30 or len(set(zip(cluster_id.tolist(), cluster_name.tolist()))) != 30:
        raise ValueError("Expected the authors' 30 named clusters")
    output = DATA / "reddit" / "dataset.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, X=X.astype(np.float32), score=score, community=np.asarray(names),
                        cluster_id=cluster_id, cluster_name=cluster_name)
    print(f"Prepared {len(names):,} communities; the partisan score is reproduced to {error:.1g}. Wrote {output}")


if __name__ == "__main__":
    prepare()
