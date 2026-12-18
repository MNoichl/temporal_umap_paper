"""Download the raw data of the paper from its original public sources.

Nothing is re-hosted: every file comes from the repository, archive or server of the people who published it,
at a pinned revision wherever the source has one. The files are written where the dataset builders expect them,
files that are already present are not downloaded again, and every file is compared with the size and SHA-256
recorded when the paper's datasets were prepared. DATA.md describes how the raw files become the prepared
datasets.

    python download_data.py                    # everything (about 5.1 GB)
    python download_data.py celegans arxiv     # only these datasets
    python download_data.py --list             # the datasets, their sources and sizes
    python download_data.py --check            # download nothing; ask every server for the size of every file
"""

import argparse
import ast
import os
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
AGENT = {"User-Agent": "temporal-umap-paper-download/1.0"}

# Size in bytes and SHA-256 of every raw file, as recorded in the provenance of the paper's prepared datasets.
# The WikiArt files and the mouse tutorial notebook have no provenance record; their values were computed from
# the copies the paper used (and, for WikiArt, agree with the hashes the Hugging Face Hub publishes).
EXPECTED = {
    "data/raw/adrd/adrd-iris.meta.json": (2838, "63949f3c586778aa9fbe2f8d8e9f84473fdaf71dfb0bd51c865c1bba58250f3b"),
    "data/raw/adrd/adrd-iris.tsv": (33131415, "e68ce644bc7b117c4cd7f177d4afc7ed09ae50bbe3f9dc16d56167f7aa8f51ea"),
    "data/raw/celegans/GSE126954_cell_annotation.csv.gz": (2814304, "9e4b1e7ca80b903bb06f0cc764790dd9845b91e923b38d6a47ca1b31b4fe30e9"),
    "data/raw/celegans/GSE126954_gene_annotation.csv.gz": (177278, "c258ebe332000f14b47937ee5eabd59463fb3b4759fce4c87a1bbe75f2396ef5"),
    "data/raw/celegans/GSE126954_gene_by_cell_count_matrix.txt.gz": (261278354, "84bef5c0e6a7f0f00cd240617dcf1c2ca9f0b2a6fcada91292ce172410eb902e"),
    "data/raw/mnist/mnist.npz": (11490434, "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"),
    "data/raw/iris_mouse/qiu-29k_subset.h5ad": (1194812077, "f065b74df7cca6df150b2ab6a53366e5907d3c07f96ae176375b771238c8e150"),
    "data/raw/iris_mouse/tutorial-embryo-source.ipynb": (1283817, "b6e2611a7d14bdf5a5a34a82df77598c5eb1f1a4134f3ffa1f2a2cd728c0b9eb"),
    "data/raw/arxiv/0000.parquet": (219707674, "6eabccde3aafaf5aed54cd1673c6f221ce64edb072b19b0aa6d9a7cfdc31fe9d"),
    "data/raw/arxiv/0001.parquet": (223096069, "afd85917f0b50e00beca9fb1567502c67ed62df5bb833264ebbf5e25c2f6570a"),
    "data/raw/arxiv/0002.parquet": (225226826, "1d9ab3379e45d072a430325bee9044c7174d8fcee1f488121f9982e828d65215"),
    "data/raw/arxiv/0003.parquet": (226434812, "832ca0dbd38f73a82e55848316ee03f0161b29a44901de28939a83cdb913ef04"),
    "data/raw/arxiv/0004.parquet": (227581919, "80bae27f0a9bea83ed0b20f7c685ccba985b05999915bed88516a42f2d2383e4"),
    "data/raw/arxiv/0005.parquet": (228209509, "d31f627f9ef177ed4c29dccc9d5d1a611f959e4d7a91f28b1d77369910fb4cb1"),
    "data/raw/arxiv/0006.parquet": (229301824, "0b2ea76fa01e385e9c22778022c1b8c37743380e68304ff4c1a305ba75d8ce80"),
    "data/raw/arxiv/0007.parquet": (228074040, "10886555571e1e1834c8132c524c9e700e1b7dcd4ec5c1f7b8e196207e628d97"),
    "data/raw/wikiart/train-00000-of-00004-3c65976b59bc0ab4.parquet": (425784763, "588ba3c572dce7d98086791d577aea7c46c8c823776b9fee2caf1cd17aea6625"),
    "data/raw/wikiart/train-00001-of-00004-441bd829579dead0.parquet": (427997182, "df295e65659a145f43af17b2f700756991a34908fb46d049ba73315f5d7bd3a8"),
    "data/raw/wikiart/train-00002-of-00004-7b0bbb36fb350222.parquet": (428892430, "fdac371a10862daa7bf822f1194aa6b7e74bb76bd0449f5088324ac69222986b"),
    "data/raw/wikiart/train-00003-of-00004-971fec8ddd44fece.parquet": (429092318, "c3de73454545c24790f72e681c858eb2b0b7962ad5bc9a7e57dd6b06e8cd7a19"),
    "data/raw/go_history/data/games.csv": (30000874, "c9dac62a7cebdd57e6d58ff54d76fcff765b50d91820b916a711125253c1fff1"),
    "data/raw/go_history/data/eras.csv": (382, "d045a76bede02200a4568b33f840d51252810a6f3c32c8e35174b5ecb76541a3"),
    "data/raw/go_history/README.md": (7406, "56e154d390582d80847a7c8df3ad09f2420a1a1e7f0c9f0a38928e7dc7750576"),
    "data/raw/go_history/LICENSE.md": (19071, "fae845447443179ecda7a2cdaf6f305e92fe8fc1b7e0c5a8f39a2e4d5de9bfce"),
    "data/raw/go_history/R/calc_game_distances.R": (1377, "0aa0118bb7630ba79466ae60636cfda92de513bb4d5b92e3c5bfce8bc8d360d3"),
    "data/raw/go_history/docs/algorithmic-workflow.md": (42884, "49dbb72071a8f12444be063dfeb8e190254764063b260bfc501259bed5d45f29"),
    "data/raw/reddit/data/embedding-metadata.tsv": (1271811, "511f5cb8fbbe2dea56029df5df1144bfd14252a47ea4f9a89de9ed9da315b1a5"),
    "data/raw/reddit/data/embedding-vectors.tsv": (18523000, "c3114b85e95d0daa60e53aab77ab2cd36e82e28011086d2f30ec77f724d08d29"),
    "data/raw/reddit/data/scores.csv": (2940306, "ee36cb5c3850fadb571c57059bc4afe159adaa292be6dfa5aee6947fadd36491"),
    "data/raw/reddit/data/social_dimensions.yaml": (3316, "57ba530dc9d75b9d7312c3fd7755ac534a34c8e3faa4ea085a0bded035b9a99e"),
    "data/raw/reddit/full_code/data/clusterings/reddit_all_numbered.csv": (287329, "1bfd62039b3d1eadf6f4bc179ffc8a9fa52449df14b1930858d4a86078fb48b9"),
}

# The two Hugging Face dataset repositories: name, pinned revision, files.
ARXIV = ("lmcinnes/arxiv_ml", "461236de68f31a73a26daebc989edcc23ff8d706", [
    "train-00000-of-00008-f3c9b137f969d545.parquet", "train-00001-of-00008-507a873471794e69.parquet",
    "train-00002-of-00008-40aa6ad008f8fda5.parquet", "train-00003-of-00008-ea2a3c0c3e7578fa.parquet",
    "train-00004-of-00008-5028f9c30b7cb5d8.parquet", "train-00005-of-00008-d941df4fec1cb1c6.parquet",
    "train-00006-of-00008-7a1d06114d3609ed.parquet", "train-00007-of-00008-645ffa1b14c383f2.parquet"])
WIKIART = ("Artificio/WikiArt", "b9190341f1939b12ce99c0b3120590e9d24033dc", [
    "train-00000-of-00004-3c65976b59bc0ab4.parquet", "train-00001-of-00004-441bd829579dead0.parquet",
    "train-00002-of-00004-7b0bbb36fb350222.parquet", "train-00003-of-00004-971fec8ddd44fece.parquet"])


def constants(module):
    """The upper-case constants at the top of one of the repository's modules.

    The URLs and pinned commits are defined once, in the builders. Those cannot simply be imported here, because
    importing them also imports what they need for preparation (Keras, h5py, rapidfuzz, ...), so only their
    top-level constant assignments are evaluated.
    """
    path = ROOT / module
    values = {"Path": Path, "__file__": str(path)}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and all(isinstance(target, ast.Name) and target.id.isupper() for target in node.targets):
            exec(compile(ast.Module([node], []), str(path), "exec"), values)
    return values


def hugging_face(repository, revision, names, local):
    return [(f"https://huggingface.co/datasets/{repository}/resolve/{revision}/data/{name}", local(i, name)) for i, name in enumerate(names)]


def raw_github(repository, commit, names, directory):
    return [(f"{repository.replace('//github.com/', '//raw.githubusercontent.com/')}/{commit}/{name}", f"{directory}/{name}") for name in names]


def datasets():
    """{name: title, source, [(URL, destination)], [services the builder queries during preparation]}, in the paper's order."""
    adrd = constants("pipeline/datasets/adrd.py")
    celegans = constants("pipeline/datasets/celegans.py")
    mnist = constants("pipeline/datasets/mnist_training.py")
    mouse = constants("pipeline/datasets/iris_mouse.py")
    go = constants("pipeline/datasets/go_history.py")
    reddit = constants("pipeline/datasets/reddit.py")
    reddit_raw = reddit["RAW"].as_posix()
    reddit_names = [name.removeprefix(reddit_raw + "/") for name in EXPECTED if name.startswith(reddit_raw + "/")]
    return {
        "adrd": dict(title="Alzheimer's literature", source="medviz.org, the public corpus of the IRIS authors",
            files=[(adrd["BASE_URL"] + name, f"{adrd['RAW'].as_posix()}/{name}") for name in ("adrd-iris.meta.json", "adrd-iris.tsv")]),
        "celegans": dict(title="C. elegans", source="NCBI GEO, series GSE126954",
            files=[(celegans["BASE"] + name, f"data/raw/celegans/{name}") for name in celegans["FILES"]]),
        "mnist_training": dict(title="MNIST CNN training", source="the MNIST file of the Keras datasets",
            files=[(mnist["URL"], "data/raw/mnist/mnist.npz")]),
        "iris_mouse": dict(title="Mouse prenatal (IRIS)", source="OSF file yd9mf and the IRIS tutorial notebook on GitHub",
            files=[(mouse["DATA_URL"], "data/raw/iris_mouse/qiu-29k_subset.h5ad"), (mouse["NOTEBOOK_URL"], "data/raw/iris_mouse/tutorial-embryo-source.ipynb")],
            services=[mouse["METADATA_URL"]]),
        "arxiv": dict(title="arXiv text", source=f"Hugging Face dataset {ARXIV[0]}, revision {ARXIV[1][:8]}",
            files=hugging_face(*ARXIV, lambda i, name: f"data/raw/arxiv/{i:04d}.parquet"),
            services=[f"https://huggingface.co/api/datasets/{ARXIV[0]}"]),
        "wikiart": dict(title="WikiArt paintings", source=f"Hugging Face dataset {WIKIART[0]}, revision {WIKIART[1][:8]}",
            files=hugging_face(*WIKIART, lambda i, name: f"data/raw/wikiart/{name}"),
            note="the artists' death years, looked up on Wikidata, are part of this repository (see DATA.md)"),
        "go_history": dict(title="Historical Go openings", source=f"GitHub babeheim/go-learning-eras, commit {go['SOURCE_COMMIT'][:8]}",
            files=raw_github(go["SOURCE_REPOSITORY"], go["SOURCE_COMMIT"], go["SOURCE_FILES"], go["RAW"].as_posix())),
        "synthetic_tree": dict(title="Branching random walk", source="simulated by pipeline.datasets.synthetic_tree", files=[],
            note="nothing to download"),
        "reddit": dict(title="Reddit communities (appendix)", source=f"GitHub CSSLab/social-dimensions, commit {reddit['COMMIT'][:8]}",
            files=raw_github("https://github.com/CSSLab/social-dimensions", reddit["COMMIT"], reddit_names, reddit_raw)),
    }


def megabytes(size):
    return f"{size / 1e6:,.1f} MB" if size >= 1e5 else f"{size / 1e3:,.1f} kB"


def verify(destination):
    """Compare a downloaded file with the recorded size and SHA-256; stop if it differs."""
    from pipeline.datasets.common import sha256
    size, digest = EXPECTED[destination]
    found = Path(destination).stat().st_size, sha256(destination)
    if found != (size, digest):
        raise SystemExit(f"\nERROR: {destination} is not the file the paper used.\n  expected {size} bytes, sha256 {digest}\n  found    {found[0]} bytes, sha256 {found[1]}\n"
                         "Delete it and run again; if it still differs, the source has changed since the paper's datasets were prepared.")


def fetch(name, spec):
    from pipeline.datasets.common import download
    print(f"{name}: {spec['title']} ({spec['source']})" + (f"; {spec['note']}" if "note" in spec else ""), flush=True)
    for url, destination in spec["files"]:
        present = Path(destination).exists()
        download(url, destination)
        verify(destination)
        print(f"  {'present' if present else 'downloaded'}, verified: {destination}", flush=True)


def remote_size(url):
    """The size the server reports, from a HEAD request or, where that is refused or gives no length, a GET of the first byte."""
    try:
        with urlopen(Request(url, method="HEAD", headers=AGENT), timeout=90) as response:
            if response.headers.get("Content-Length"):
                return int(response.headers["Content-Length"])
    except HTTPError:
        pass
    with urlopen(Request(url, headers={**AGENT, "Range": "bytes=0-0"}), timeout=90) as response:
        if response.status == 206:
            return int(response.headers["Content-Range"].rsplit("/", 1)[1])
        return int(response.headers["Content-Length"])


def check(name, spec):
    """Ask the servers for every file's size without downloading anything; return the number of problems."""
    problems = 0
    print(f"{name}: {spec['title']}" + ("" if spec["files"] else f" ({spec.get('note')})"), flush=True)
    for url, destination in spec["files"]:
        expected = EXPECTED[destination][0]
        try:
            size = remote_size(url)
            status = "ok" if size == expected else f"SIZE DIFFERS, expected {expected} bytes"
        except Exception as error:
            size, status = None, f"FAILED: {error}"
        problems += status != "ok"
        print(f"  {status:4}  {megabytes(size) if size is not None else '':>11}  {url}", flush=True)
    for url in spec.get("services", []):
        try:
            with urlopen(Request(url, headers=AGENT), timeout=90) as response:
                response.read(1)
            status = "ok"
        except Exception as error:
            status = f"FAILED: {error}"
        problems += status != "ok"
        print(f"  {status:4}  {'(service)':>11}  {url}", flush=True)
    return problems


def main():
    available = datasets()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="*", metavar="dataset", help="any of: " + ", ".join(available) + " (default: all)")
    parser.add_argument("--list", action="store_true", help="print the datasets with their sources and sizes")
    parser.add_argument("--check", action="store_true", help="download nothing; verify that every URL is reachable and print its size")
    args = parser.parse_args()
    unknown = [name for name in args.datasets if name not in available]
    if unknown:
        parser.error(f"unknown dataset(s) {', '.join(unknown)}; choose from {', '.join(available)}")
    os.chdir(ROOT)  # destinations are relative to the repository, as in the builders
    chosen = {name: available[name] for name in available if name in args.datasets or not args.datasets}
    if args.list:
        for name, spec in chosen.items():
            size = sum(EXPECTED[destination][0] for _, destination in spec["files"])
            print(f"{name:18} {megabytes(size) if spec['files'] else '-':>11}  {len(spec['files']):2} files  {spec['title']}: {spec['source']}"
                  + (f"; {spec['note']}" if "note" in spec else ""))
        print(f"{'total':18} {megabytes(sum(EXPECTED[destination][0] for spec in chosen.values() for _, destination in spec['files'])):>11}")
    elif args.check:
        problems = sum(check(name, spec) for name, spec in chosen.items())
        print("Every URL is reachable and has the recorded size." if not problems else f"{problems} URL(s) failed or differ.")
        sys.exit(bool(problems))
    else:
        for name, spec in chosen.items():
            fetch(name, spec)
        print("All requested raw files are present and verified. DATA.md lists the preparation commands.")


if __name__ == "__main__":
    main()
