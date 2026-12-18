"""Alzheimer's literature: the public corpus of the IRIS authors, step 1 of 2 (the records).

17,518 papers dated 1975 or later, with their publication dates and the 14 named topic groups of the release.
The released two-dimensional positions are not used. The release has no high-dimensional vectors, so the texts
are embedded again in step 2 (``pipeline.datasets.adrd_embed``).

    python -m pipeline.datasets.adrd
"""

import csv
import datetime as dt
import json
from pathlib import Path

from .common import download, sha256

RAW = Path("data/raw/adrd")
PREPARED = Path("data/processed/adrd")
BASE_URL = "https://medviz.org/dataset/medviz/"
MODEL = "BAAI/llm-embedder"
REVISION = "c3e8ac86ff4859012570d6b59341fe67b88e55ad"
PREFIX = "Represent this document for retrieval: "


def fractional_year(date):
    value = dt.date.fromisoformat(date)
    start, end = dt.date(value.year, 1, 1), dt.date(value.year+1, 1, 1)
    return value.year + (value-start).days / (end-start).days


def records_from_source(path, metadata):
    topics = {row["color"].lower(): row["label"] for row in metadata["config"]["color_legend"]}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len({row["pid"] for row in rows}) != len(rows):
        raise ValueError("Duplicate PubMed identities in the public corpus")
    records = []
    for index, row in enumerate(rows):
        date = dt.date.fromisoformat(row["date"])
        if date.year < 1975:
            continue
        title, abstract = row["title"].strip(), row["abstract"].strip()
        if not title or row["color"].lower() not in topics:
            raise ValueError("Missing title or unknown published topic color")
        records.append(dict(entity_id=row["pid"], date=row["date"], time=fractional_year(row["date"]),
            title=title, abstract=abstract, text=title + ("\n"+abstract if abstract else ""),
            label=topics[row["color"].lower()], color=row["color"].lower(),
            source_row=index, citation_count=int(float(row["citation_count"] or 0))))
    return rows, records


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in ("adrd-iris.meta.json", "adrd-iris.tsv"):
        download(BASE_URL+name, RAW / name)
    metadata = json.loads((RAW / "adrd-iris.meta.json").read_text())
    original, records = records_from_source(RAW / "adrd-iris.tsv", metadata)
    if len(original) != 17533 or len(records) != 17518:
        raise ValueError("Public release differs from the audited 17,533 / 17,518-paper corpus")
    PREPARED.mkdir(parents=True, exist_ok=True)
    config = dict(source_url=BASE_URL+"adrd-iris.tsv", metadata_url=BASE_URL+"adrd-iris.meta.json",
        raw_sha256={name:sha256(RAW/name) for name in ("adrd-iris.tsv", "adrd-iris.meta.json")},
        raw_records=len(original), selected_records=len(records), selection="All papers dated 1975 or later; no subsampling",
        model=MODEL, revision=REVISION, instruction=PREFIX, pooling="CLS", normalize=True, max_tokens=512,
        input="Title, newline, abstract; title alone when abstract missing",
        time_semantics="Published PubMed date as fractional calendar year, accounting for leap years; no jitter",
        label_semantics="14 named topic groups from released metadata color legend, joined by row color",
        source_difference="IRIS reports 15 topics; public viewer release exposes 14. Original high-dimensional vectors are absent. We re-embed text with the cited LLM-Embedder family and explicit inference settings.",
        missing_abstracts=sum(not row["abstract"] for row in records),
        labels_used_for_training=False, source_2d_coordinates_used=False, preparation_sha256=sha256(__file__))
    source = PREPARED / "records.jsonl"
    serialized = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in records)
    config_path = PREPARED / "preparation.json"
    if config_path.exists() and (json.loads(config_path.read_text()) != config or source.read_text() != serialized):
        raise ValueError("Changed corpus or configuration; preserve existing run and choose fresh paths")
    source.write_text(serialized, encoding="utf-8")
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False)+"\n")
    print(f"Prepared {len(records):,} title/abstract records; {config['missing_abstracts']} title-only papers", flush=True)


if __name__ == "__main__":
    main()
