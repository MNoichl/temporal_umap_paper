"""Looks up the death and birth years of the WikiArt artists on Wikidata, for the showcase figure.

The showcase only shows typical paintings by artists who died by 1955. An artist's name is matched against the
English label or alias of people whose occupation is painter; if several match, the latest death year is kept.
Names without a match (often those written without accents) are left out.

The result used for the paper is kept under version control as pipeline/datasets/wikiart_artist_deaths.json,
because Wikidata changes over time; this script is only needed to rebuild it. It needs the prepared dataset
data/processed/wikiart/dataset.npz and writes {artist: [death year, birth year or null]}.

    python -m pipeline.datasets.wikiart_artist_deaths            # overwrites the file under version control
    python -m pipeline.datasets.wikiart_artist_deaths other.json
"""

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from ..config import DATA

OUTPUT = Path(__file__).with_suffix(".json")
SERVICE = "https://query.wikidata.org/sparql?format=json&query="
QUERY = ("SELECT ?name (MAX(YEAR(?d)) AS ?death) (MIN(YEAR(?b)) AS ?birth) WHERE { VALUES ?name { %s } "
         "{ ?p rdfs:label ?name } UNION { ?p skos:altLabel ?name } ?p wdt:P106 wd:Q1028181; wdt:P570 ?d. "
         "OPTIONAL { ?p wdt:P569 ?b } } GROUP BY ?name")
BATCH = 40


def lookup(names):
    """{name: [death year, birth year or None]} for the names Wikidata knows as painters who have died."""
    found = {}
    for start in range(0, len(names), BATCH):
        values = " ".join('"%s"@en' % name.replace("\\", "").replace('"', "") for name in names[start:start + BATCH])
        request = urllib.request.Request(SERVICE + urllib.parse.quote(QUERY % values), headers={"User-Agent": "research-script/0.1"})
        rows = []
        for attempt in range(4):
            try:
                rows = json.load(urllib.request.urlopen(request, timeout=90))["results"]["bindings"]
                break
            except Exception as error:
                print("retry", start, error, flush=True)
                time.sleep(10)
        for row in rows:
            if "death" in row and "name" in row:
                found[row["name"]["value"]] = [int(row["death"]["value"]), int(row["birth"]["value"]) if "birth" in row else None]
        print(f"{min(start + BATCH, len(names))} of {len(names)} artists looked up, {len(found)} found", flush=True)
        time.sleep(1)
    return found


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT
    with np.load(DATA / "wikiart" / "dataset.npz") as data:
        names = sorted({name.strip() for name in data["artist"].astype(str).tolist()})
    output.write_text(json.dumps(lookup(names), ensure_ascii=False, indent=0))
    print("Wrote", output)


if __name__ == "__main__":
    main()
