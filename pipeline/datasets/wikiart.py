"""WikiArt paintings, with image embeddings computed for the paper (Hugging Face: Artificio/WikiArt).

The source has 103,250 paintings with title, artist, date, genre, style and the image itself. The date is free
text ("1920", "c.1885", "July 1890", "None"); the first four-digit number is taken as the year, and undated
paintings and those before 1400 are left out. Paintings of one year get a random position within it, so that
time has no ties. Three steps: choose the paintings, write their images to disk, embed the images with SigLIP 2
(needs PyTorch and transformers, ``requirements-embedding.txt``).

    python -m pipeline.datasets.wikiart             # all 76,536 dated paintings: data/processed/wikiart
"""

import argparse
import re
from pathlib import Path

import numpy as np

from .common import save_dataset

RAW = Path("data/raw/wikiart")
MODEL = "google/siglip2-base-patch16-224"
SEED, FIRST_YEAR = 42, 1400
SHIPPED_COMPONENTS = 100  # dimensions kept of the source's own embedding, which stands in as X until the images are embedded
COMPONENTS, BATCH = 100, 32


def choose(folder):
    """The dated paintings with year, style and the other metadata."""
    import pyarrow.parquet as pq
    columns = ["title", "artist", "date", "genre", "style", "filename"]
    meta = {name: [] for name in columns}
    blocks = []
    for path in sorted(RAW.glob("*.parquet")):
        table = pq.read_table(path, columns=[*columns, "embeddings_pca512"])
        for name in columns:
            meta[name] += table.column(name).to_pylist()
        blocks.append(np.stack(table.column("embeddings_pca512").to_numpy(zero_copy_only=False)).astype(np.float32)[:, :SHIPPED_COMPONENTS])
    X = np.concatenate(blocks)
    meta = {name: np.array(values, dtype=str) for name, values in meta.items()}
    found = [re.search(r"\d{4}", date) for date in meta["date"]]
    year = np.array([int(match.group()) if match else -1 for match in found])
    eligible = np.where((year >= FIRST_YEAR) & (year <= 2025))[0]
    rng = np.random.default_rng(SEED)
    chosen = np.sort(rng.choice(eligible, len(eligible), replace=False))  # all of them; the draw keeps the random numbers that follow as they were
    time = year[chosen] + rng.uniform(0, 1, len(chosen))
    save_dataset(folder, dict(X=X[chosen], time=time, label=meta["style"][chosen], genre=meta["genre"][chosen], artist=meta["artist"][chosen],
        title=meta["title"][chosen], year=year[chosen], entity_id=meta["filename"][chosen]), dict(
        dataset="WikiArt paintings (Hugging Face: Artificio/WikiArt)", seed=SEED, paintings=len(year), dated=int((year > 0).sum()),
        eligible=len(eligible), first_year=FIRST_YEAR,
        features=f"first {SHIPPED_COMPONENTS} of the 512 dimensions of the dataset's own image embedding (embeddings_pca512; model not documented)",
        time_semantics="Year in the painting's date field, plus a random position within the year.",
        label="Art style as recorded by WikiArt.", labels_used_for_training=False))


def export(folder):
    """Write the image files of the chosen paintings to data/raw/wikiart/images."""
    import pyarrow.parquet as pq
    wanted = set(np.load(folder / "dataset.npz")["entity_id"].astype(str).tolist())
    (RAW / "images").mkdir(exist_ok=True)
    for path in sorted(RAW.glob("*.parquet")):
        table = pq.read_table(path, columns=["filename", "image"])
        for name, image in zip(table.column("filename").to_pylist(), table.column("image").to_pylist()):
            if name in wanted:
                (RAW / "images" / name).write_bytes(image["bytes"])
    print(len(list((RAW / "images").iterdir())), "images of", len(wanted))


def embed(folder, output):
    """Embed the images with SigLIP 2 and keep 100 principal components."""
    import torch
    from PIL import Image
    from sklearn.decomposition import PCA
    from transformers import AutoModel, AutoProcessor
    with np.load(folder / "dataset.npz") as data:
        sample = {key: data[key] for key in data.files}
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    names, blocks = sample["entity_id"].astype(str), []
    for start in range(0, len(names), BATCH):
        images = [Image.open(RAW / "images" / name).convert("RGB") for name in names[start:start + BATCH]]
        with torch.no_grad():
            features = model.get_image_features(**processor(images=images, return_tensors="pt").to(device))
        features = getattr(features, "pooler_output", features)
        blocks.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy())
        if start % (BATCH * 100) == 0:
            print(start, flush=True)
    raw = np.concatenate(blocks)
    X = PCA(COMPONENTS, random_state=0).fit_transform(raw).astype(np.float32)
    save_dataset(output, dict(sample, X=X), dict(
        dataset="WikiArt paintings (Hugging Face: Artificio/WikiArt), images re-embedded", model=MODEL, embedding_dimensions=int(raw.shape[1]),
        features=f"pooled image embedding of {MODEL}, L2-normalised, {COMPONENTS} principal components",
        sample=f"identical to {folder}", time_semantics="Year in the painting's date field, plus a random position within the year.",
        label="Art style as recorded by WikiArt.", labels_used_for_training=False))
    np.save(output / "embedding_full.npy", raw)
    print(X.shape, raw.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", nargs="+", default=["choose", "export", "embed"], choices=["choose", "export", "embed"])
    args = parser.parse_args()
    chosen, output = Path("data/processed/wikiart_paintings"), Path("data/processed/wikiart")
    if "choose" in args.steps:
        choose(chosen)
    if "export" in args.steps:
        export(chosen)
    if "embed" in args.steps:
        embed(chosen, output)


if __name__ == "__main__":
    main()
