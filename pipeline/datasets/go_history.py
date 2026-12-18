"""Historical Go openings from Beheim's pinned, public analytical release.

Two steps. First an era-balanced sample of 12,000 games, from which the 256 landmark games are drawn; then every
game with a complete 50-move opening, described by its distances to the same landmarks. The paper uses the second.

    python -m pipeline.datasets.go_history
"""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import re

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from .common import download, save_dataset, sha256

SOURCE_COMMIT = "8be9e120dc4b0961a681c760664c64ddb6fcd838"
SOURCE_REPOSITORY = "https://github.com/babeheim/go-learning-eras"
RAW = Path("data/raw/go_history")
OUTPUT = Path("data/processed/go_history_sample")
FULL = Path("data/processed/go_history")
SOURCE_FILES = ("data/games.csv", "data/eras.csv", "README.md", "LICENSE.md",
                "R/calc_game_distances.R", "docs/algorithmic-workflow.md")
MOVES = 50


def encode_opening(opening, moves=MOVES):
    """One Unicode symbol per board intersection, so edits count whole moves."""
    coordinates = opening.split(";")
    if len(coordinates) != moves or any(re.fullmatch(r"[a-s]{2}", move) is None for move in coordinates):
        raise ValueError(f"Expected {moves} observed board moves; missing/padded moves are excluded")
    return "".join(chr(0x1000 + 19 * (ord(move[0]) - ord("a")) + ord(move[1]) - ord("a"))
                   for move in coordinates)


def opening_label(opening):
    """Black/White's first two locations in ordinary Go board coordinates."""
    letters = "ABCDEFGHJKLMNOPQRST"  # Go board notation skips I.
    return " / ".join(f"{letters[ord(move[0])-ord('a')]}{19-(ord(move[1])-ord('a'))}"
                      for move in opening.split(";")[:2])


def balanced_rows(rows, eras, samples, seed=42):
    if samples <= 0 or samples % len(eras):
        raise ValueError("Sample count must be positive and divisible by the number of eras")
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    chosen = []
    for era in eras:
        candidates = np.array([i for i, row in enumerate(rows) if row["era"] == era["name"]])
        if len(candidates) < samples // len(eras):
            raise ValueError(f"Not enough complete openings in era {era['name']}")
        chosen.extend(rng.choice(candidates, samples // len(eras), replace=False).tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def landmark_features(sequences, landmarks):
    distances = process.cdist(sequences, [sequences[i] for i in landmarks],
                              scorer=Levenshtein.distance, dtype=np.uint8, workers=2)
    return distances.astype(np.float32) / MOVES


def load_source():
    with (RAW / "data/games.csv").open(newline="") as file:
        games = list(csv.DictReader(file))
    with (RAW / "data/eras.csv").open(newline="") as file:
        eras = list(csv.DictReader(file))
    ids = [game["hash_id"] for game in games]
    if len(ids) != len(set(ids)):
        raise ValueError("Released game identities are not unique")
    return games, eras


def prepare(samples=12000, landmarks=256, seed=42, output=OUTPUT):
    output = Path(output)
    configuration = dict(samples=samples, landmarks=landmarks, seed=seed, moves=MOVES,
                         source_commit=SOURCE_COMMIT)
    if (output / "provenance.json").exists():
        existing = json.loads((output / "provenance.json").read_text())
        if existing["configuration"] != configuration or existing["preparation_sha256"] != sha256(__file__):
            raise ValueError("Preparation changed; choose a fresh --output")
        for path, expected in existing["raw_sha256"].items():
            if sha256(path) != expected:
                raise ValueError(f"Changed raw Go input: {path}")
        if sha256(output / "dataset.npz") != existing["dataset_sha256"]:
            raise ValueError("Changed prepared Go dataset")
        if sha256(output / "landmarks.npz") != existing["landmark_sha256"]:
            raise ValueError("Changed Go landmark identities")
        print(f"Keeping prepared Go openings: {output}", flush=True)
        return
    urls = {}
    for name in SOURCE_FILES:
        url = f"https://raw.githubusercontent.com/babeheim/go-learning-eras/{SOURCE_COMMIT}/{name}"
        download(url, RAW / name)
        urls[str(RAW / name)] = url
    games, eras = load_source()
    valid, excluded = [], []
    for index, game in enumerate(games):
        try:
            encode_opening(game["opening"])
        except ValueError:
            excluded.append(index)
        else:
            valid.append(index)
    complete = [games[index] for index in valid]
    selected = np.asarray(valid)[balanced_rows(complete, eras, samples, seed)]
    records = [games[index] for index in selected]
    time = np.array([float(row["year"]) for row in records])
    if not 1 <= landmarks <= samples or np.any((time < 1600) | (time > 2024)):
        raise ValueError("Invalid landmark count or historical years")
    starts = np.array([int(era["start_year"]) for era in eras])
    for row in records:
        expected = eras[np.searchsorted(starts, int(row["year"]), side="right") - 1]["name"]
        if expected != row["era"]:
            raise ValueError("Historical era disagrees with the supplied year")
    sequences = [encode_opening(row["opening"]) for row in records]
    landmark_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])
    anchors = np.sort(landmark_rng.choice(samples, landmarks, replace=False))
    features = landmark_features(sequences, anchors)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "landmarks.npz", selected_indices=anchors,
                        game_id=np.array([records[i]["hash_id"] for i in anchors]),
                        encoded_sequence=np.array([sequences[i] for i in anchors]))
    provenance = dict(dataset="Historical professional Go openings (Beheim 2025)",
        doi="10.1017/ehs.2025.10016", source=SOURCE_REPOSITORY,
        source_url=SOURCE_REPOSITORY, source_commit=SOURCE_COMMIT, source_urls=urls,
        configuration=configuration, released_games=len(games), complete_openings=len(complete),
        excluded_incomplete_openings=len(excluded), excluded_source_rows=excluded,
        raw_sha256={path: sha256(path) for path in urls},
        preparation_sha256=sha256(__file__), rapidfuzz_version=version("rapidfuzz"),
        landmark_sha256=sha256(output / "landmarks.npz"),
        selection="Seeded uniform sampling without replacement within each of the six author-defined eras; equal era counts",
        eras=[dict(era, selected_games=samples // len(eras),
                   complete_games=sum(row["era"] == era["name"] for row in complete)) for era in eras],
        preprocessing="256 uniformly sampled landmark openings; one Unicode symbol per board intersection; exact unit-cost Levenshtein distance on each 50-move sequence divided by 50. Euclidean distances between these landmark-distance vectors are used by all five methods and all geometry scores.",
        original_geometry="Author study uses direct sequence edit distances and classical 2D MDS on 1,000 games per era. Our vector representation and 2,000 games per era are an adaptation, not a reproduction of that MDS.",
        symmetry="Retain the authors' released, standardized orientation; no new rotations, reflections or supplied projections",
        time_column="year", time_semantics="Supplied calendar year, 1600-2024; within-year ties retained; date precision not invented",
        time_range=[float(time.min()), float(time.max())], distinct_times=len(np.unique(time)),
        label_column="First two move locations, Black / White, in standard Go coordinates",
        labels_used_for_training=False, time_in_features=False,
        era_used_for="Sampling only; no historical era, year, player identity, outcome or precomputed 2D map enters feature vectors",
        license="CC BY-NC-SA 4.0 for the released analytical repository; separate upstream GoGoD terms take precedence where applicable",
        license_url=f"{SOURCE_REPOSITORY}/blob/{SOURCE_COMMIT}/LICENSE.md",
        raw_database="GoGoD July 2024; use the public analytical CSV, not a downloaded commercial SGF collection")
    save_dataset(output, dict(X=features, time=time,
        label=np.array([opening_label(row["opening"]) for row in records]),
        entity_id=np.array([row["hash_id"] for row in records]), source_row=selected,
        era=np.array([row["era"] for row in records]), opening=np.array([row["opening"] for row in records])), provenance)


def full(sampled=OUTPUT, output=FULL):
    """Every game with a complete opening, with the landmark games of the sample `sampled`."""
    sampled = Path(sampled)
    games, eras = load_source()
    records = []
    for game in games:
        try:
            encode_opening(game["opening"])
        except ValueError:
            continue
        records.append(game)
    with np.load(sampled / "landmarks.npz") as saved:
        landmarks, landmark_ids = saved["encoded_sequence"].tolist(), saved["game_id"]
    sequences = [encode_opening(row["opening"]) for row in records]
    lookup = {row["hash_id"]: sequence for row, sequence in zip(records, sequences)}
    if [lookup[name] for name in landmark_ids.tolist()] != landmarks:
        raise ValueError("The saved landmark games do not match the source")
    features = process.cdist(sequences, landmarks, scorer=Levenshtein.distance, dtype=np.uint8, workers=8).astype(np.float32) / MOVES
    time = np.array([float(row["year"]) for row in records])
    with np.load(sampled / "dataset.npz") as saved:  # the 12,000 rows must come out identical
        rows = {name: i for i, name in enumerate(row["hash_id"] for row in records)}
        np.testing.assert_array_equal(features[[rows[name] for name in saved["entity_id"].tolist()]], saved["X"])
    save_dataset(output, dict(X=features, time=time, label=np.array([opening_label(row["opening"]) for row in records]),
        entity_id=np.array([row["hash_id"] for row in records]), era=np.array([row["era"] for row in records])), dict(
        dataset="Historical professional Go openings (Beheim 2025), every complete opening", doi="10.1017/ehs.2025.10016",
        source=SOURCE_REPOSITORY, source_commit=SOURCE_COMMIT, released_games=len(games), complete_openings=len(records),
        selection="All games with a complete 50-move opening; no era balancing, so the number of games per era is that of the corpus",
        eras={era["name"]: sum(row["era"] == era["name"] for row in records) for era in eras},
        landmarks=f"the 256 landmark games of {sampled} (drawn from 2,000 games per era)", landmark_sha256=sha256(sampled / "landmarks.npz"),
        preprocessing="exact unit-cost Levenshtein distance of each 50-move opening to the 256 landmark openings, divided by 50",
        time_column="year", distinct_times=len(np.unique(time)), labels_used_for_training=False, time_in_features=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=12000)
    parser.add_argument("--landmarks", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.samples, args.landmarks, args.seed, args.output)
    full(args.output)


if __name__ == "__main__":
    main()
