"""Alzheimer's literature, step 2 of 2: embed title and abstract of every paper with BAAI/llm-embedder.

The model is pinned by revision and used in its document-retrieval mode (CLS pooling, unit length, 512 tokens);
no dimensionality reduction follows. Blocks of 256 documents are saved as they finish, so an interrupted run
resumes. Needs PyTorch and transformers (``requirements-embedding.txt``).

    python -m pipeline.datasets.adrd_embed --device auto
"""

import argparse
from importlib import metadata
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .adrd import PREPARED, MODEL, REVISION, PREFIX
from .common import save_dataset, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "auto"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested Apple GPU is unavailable in this process")
    config = json.loads((PREPARED / "preparation.json").read_text())
    records = [json.loads(line) for line in (PREPARED / "records.jsonl").read_text().splitlines()]
    job = dict(preparation_sha256=sha256(PREPARED/"preparation.json"), records_sha256=sha256(PREPARED/"records.jsonl"),
               embedding_source_sha256=sha256(__file__), model=MODEL, revision=REVISION,
               prefix=PREFIX, device=device, batch_size=args.batch_size, dtype="float32", max_tokens=512)
    output = PREPARED / "embedding"
    output.mkdir(parents=True, exist_ok=True)
    job_path = output / "job.json"
    if job_path.exists() and json.loads(job_path.read_text()) != job:
        raise ValueError("Changed embedding job; preserve the existing checkpoints")
    job_path.write_text(json.dumps(job, indent=2)+"\n")
    if (PREPARED / "dataset.npz").exists():
        saved = json.loads((PREPARED/"provenance.json").read_text())
        if saved["embedding_job"] != job or saved["dataset_sha256"] != sha256(PREPARED/"dataset.npz"):
            raise ValueError("Changed completed embeddings")
        print("Reusing verified completed embeddings", flush=True)
        return
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=".cache/huggingface/hub")
    model = AutoModel.from_pretrained(MODEL, revision=REVISION, cache_dir=".cache/huggingface/hub",
                                      attn_implementation="sdpa").to(device).eval()
    # Sort for batching only; persist vectors in original PubMed row order.
    lengths = np.array([len(tokenizer.encode(PREFIX+row["text"], truncation=False)) for row in records])
    order = np.argsort(lengths, kind="stable")
    block_size = 256
    started = time.monotonic()
    for start in range(0, len(records), block_size):
        selected = order[start:start+block_size]
        path = output / f"block_{start:05d}.npz"
        if path.exists():
            with np.load(path) as data:
                if not np.array_equal(data["rows"], selected) or data["X"].shape != (len(selected), model.config.hidden_size):
                    raise ValueError("Changed or incomplete embedding block")
            continue
        vectors = []
        before = time.monotonic()
        for offset in range(0, len(selected), args.batch_size):
            indices = selected[offset:offset+args.batch_size]
            batch = tokenizer([PREFIX+records[i]["text"] for i in indices], padding=True,
                              truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state[:, 0]
                vector = torch.nn.functional.normalize(hidden, p=2, dim=1).cpu().numpy()
            if not np.isfinite(vector).all():
                raise ValueError("Nonfinite text embeddings")
            vectors.append(vector)
        np.savez_compressed(path, rows=selected, X=np.concatenate(vectors))
        done = min(start+block_size, len(records))
        print(f"Embedded {done:,}/{len(records):,}; {time.monotonic()-before:.1f}s/block; "
              f"elapsed {(time.monotonic()-started)/60:.1f} min", flush=True)
    X = np.empty((len(records), model.config.hidden_size), dtype=np.float32)
    for path in sorted(output.glob("block_*.npz")):
        with np.load(path) as data:
            X[data["rows"]] = data["X"]
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)
    arrays = dict(X=X, **{key:np.array([row[key] for row in records]) for key in
                         ("time", "label", "entity_id", "title", "date", "color", "source_row", "citation_count")})
    provenance = dict(config, dataset="IRIS public Alzheimer's neuroimaging literature (ADRD)",
        embedding_job=job, embedding_seconds=time.monotonic()-started,
        tokenizer_length_quantiles=np.quantile(lengths, [0, .5, .9, .99, 1]).tolist(),
        truncated_documents=int((lengths>512).sum()), embedding_pca=False,
        packages={name:metadata.version(name) for name in ("torch", "transformers", "huggingface_hub", "numpy")},
        checkpoints_sha256={str(path):sha256(path) for path in sorted(output.glob("block_*.npz"))})
    save_dataset(PREPARED, arrays, provenance)


if __name__ == "__main__":
    main()
