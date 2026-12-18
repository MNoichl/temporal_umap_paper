# Data

This repository contains no data. `download_data.py` fetches every raw file from its original public source, and
one builder per dataset in `pipeline/datasets/` turns the raw files into the prepared `data/processed/<name>/dataset.npz`
that the later blocks read.

```
python download_data.py                  # everything, about 5.1 GB
python download_data.py celegans arxiv   # only these datasets
python download_data.py --list           # datasets, sources, sizes
python download_data.py --check          # download nothing; ask every server for the size of every file
```

Files that are already present are not downloaded again. Every raw file is compared with the size and SHA-256
recorded when the paper's datasets were prepared, and the script stops if one differs. Sources that have
revisions (GitHub, Hugging Face) are pinned to the commit the paper used; GEO, OSF, medviz.org and the Keras
MNIST file have no revisions, so for them the hash is the only guarantee that the file is the same.

| Name | Dataset | Source | Download | Observations | Builder |
|---|---|---|---|---|---|
| `adrd` | Alzheimer's literature | medviz.org, the public corpus of the IRIS authors | 33 MB | 17,518 | `adrd`, then `adrd_embed` |
| `celegans` | *C. elegans* embryogenesis | NCBI GEO, GSE126954 | 264 MB | 86,024 | `celegans` |
| `mnist_training` | MNIST classifier training | MNIST file of the Keras datasets | 11 MB | 120,000 | `mnist_training` |
| `iris_mouse` | Mouse prenatal development | OSF file `yd9mf` (released by the IRIS authors) | 1.2 GB | 28,604 | `iris_mouse` |
| `arxiv` | arXiv | Hugging Face `lmcinnes/arxiv_ml` | 1.8 GB | 281,816 | `arxiv` |
| `wikiart` | WikiArt | Hugging Face `Artificio/WikiArt` | 1.7 GB | 76,536 | `wikiart` |
| `go_history` | Go openings | GitHub `babeheim/go-learning-eras` | 30 MB | 118,193 | `go_history` |
| `synthetic_tree` | Branching random walk | simulated | none | 36,000 | `synthetic_tree` |
| `reddit` | Reddit communities (appendix) | GitHub `CSSLab/social-dimensions` | 23 MB | 10,006 | `reddit` |

Each builder is run as `python -m pipeline.datasets.<builder>` from the repository root, and its defaults give
the paper's version of the dataset. Each writes a `provenance.json` next to `dataset.npz`, with the sources, the
file hashes and the settings.

## What each builder does

**Alzheimer's literature.** `adrd` keeps the 17,518 papers dated 1975 or later, with publication date and the 14
named topic groups of the release. The release has no high-dimensional vectors, so `adrd_embed` embeds title and
abstract with `BAAI/llm-embedder` (pinned revision; document-retrieval mode, 768 dimensions, no reduction). The
released two-dimensional positions are not used.

**C. elegans.** All 86,024 cells that pass the authors' quality flag. Counts per 10,000, log, the 2,000 most
variable genes, 50 principal components. Time is the authors' estimated embryo age in minutes.

**MNIST classifier training.** A small convolutional network (the set-up of Quinn et al.'s InPCA example) is
trained on MNIST; at 12 checkpoints from step 0 to 2,000 its ten class probabilities for the 10,000 test images
are recorded. An observation is one image at one checkpoint, and time is the training step. Needs Keras with
TensorFlow.

**Mouse prenatal development.** The 28,604-cell subset released with the IRIS tutorial; 300 principal components
of the authors' normalized expression. Time is the embryonic day.

**arXiv.** Every paper of the dataset, with the published 768-dimensional embedding of title and abstract. Time
is the date the paper was created; the class is the first listed category.

**WikiArt.** Three steps in one builder: choose the paintings (all with a year from 1400 on; a painting gets a
random position within its year, so time has no ties), write their images to disk, embed the images with
`google/siglip2-base-patch16-224` and keep 100 principal components.
The first figure of the paper shows only paintings by artists who died before 1956. Their death years were
looked up on Wikidata with `pipeline/datasets/wikiart_artist_deaths.py`; because Wikidata changes over time, the
result of that lookup is kept in the repository (`pipeline/datasets/wikiart_artist_deaths.json`).

**Go openings.** Every game with a complete 50-move opening. A game is described by the edit distances of its
opening to 256 landmark openings, which are drawn from an era-balanced sample of 12,000 games
(`data/processed/go_history_sample`, built first by the same builder). Time is the year of the game.

**Branching random walk.** Simulated: a Gaussian random walk in 60 dimensions that splits into two at times 0.2,
0.45 and 0.6, observed with noise at 36,000 random times.

**Reddit communities.** The community embeddings and partisan scores of Waller and Anderson (2021): 10,006
communities, 150 dimensions. The partisan score takes the place of time. The builder downloads its five files
itself, so `download_data.py reddit` is optional.

## What reproduces exactly

Rebuilt from the raw files with the code in this repository, the simulated data, Go, arXiv and the choice of
WikiArt paintings came out identical, value by value, to the datasets used for the paper. The datasets that
involve a principal component analysis, model training or model inference (C. elegans, mouse, MNIST, the
Alzheimer's and WikiArt embeddings) depend on hardware and library versions in the last digits; expect the same
shape and closely matching values, not identical files.

The embedding steps need `requirements-embedding.txt`; the paper's embeddings were computed on an Apple GPU.
