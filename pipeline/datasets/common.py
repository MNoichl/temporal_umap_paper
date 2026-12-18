"""Shared helpers of the dataset builders: downloads, file hashes, saving a prepared dataset with its provenance."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_json(url):
    with urlopen(Request(url, headers={"User-Agent": "temporal-umap-paper/0.1"}), timeout=90) as response:
        return json.load(response), dict(response.headers)


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    temporary = destination.with_name(destination.name + ".part")
    print(f"Downloading {url}", flush=True)
    with urlopen(Request(url, method="HEAD"), timeout=90) as response:
        size = int(response.headers.get("Content-Length", 0))
        ranged = response.headers.get("Accept-Ranges") == "bytes"
    if size >= 64 * 1024 * 1024 and ranged:
        offset = temporary.stat().st_size if temporary.exists() else 0
        intervals = [(start, min(start + 16 * 1024 * 1024, size) - 1)
                     for start in range(offset, size, 16 * 1024 * 1024)]
        def fetch_interval(interval):
            start, end = interval
            chunk = temporary.with_name(f"{temporary.name}.{start}-{end}")
            if chunk.exists() and chunk.stat().st_size == end - start + 1:
                return chunk
            request = Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=120) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError("Server did not honor the requested byte range")
                with chunk.open("wb") as stream:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        stream.write(block)
            if chunk.stat().st_size != end - start + 1:
                raise ValueError(f"Incomplete range download: {chunk}")
            return chunk
        with ThreadPoolExecutor(max_workers=4) as pool:
            chunks = list(pool.map(fetch_interval, intervals))
        with temporary.open("ab") as stream:
            for chunk in chunks:
                with chunk.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        stream.write(block)
                chunk.unlink()
        if temporary.stat().st_size != size:
            raise ValueError("Assembled download size differs from server metadata")
        temporary.replace(destination)
        print(f"Saved {destination} ({size / 1e6:.1f} MB)", flush=True)
        return destination
    with urlopen(Request(url, headers={"User-Agent": "temporal-umap-paper/0.1"}), timeout=120) as response:
        expected = response.headers.get("Content-Length")
        with temporary.open("wb") as stream:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(block)
        if expected and temporary.stat().st_size != int(expected):
            raise ValueError(f"Incomplete download: {temporary}")
    temporary.replace(destination)
    print(f"Saved {destination} ({destination.stat().st_size / 1e6:.1f} MB)", flush=True)
    return destination


def save_dataset(directory, arrays, provenance):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    X, time = arrays["X"], arrays["time"]
    if X.ndim != 2 or time.shape != (len(X),) or not np.isfinite(X).all() or not np.isfinite(time).all():
        raise ValueError("Expected finite features and one finite timestamp per observation")
    np.savez_compressed(directory / "dataset.npz", **arrays)
    provenance.update(samples=len(X), dimensions=X.shape[1], dataset_sha256=sha256(directory / "dataset.npz"))
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n")
    print(f"Prepared {directory}: {X.shape}", flush=True)
