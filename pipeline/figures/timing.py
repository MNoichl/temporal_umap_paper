"""Run times: seconds against dataset size, and where stock UMAP and our method spend their time.

Panel a: seconds for 500 epochs against the number of observations, for stock UMAP in three settings (the library
as it comes; its new layout pipeline with that pipeline's default start; the new pipeline with a spectral start)
and for our method. Subsamples of WikiArt are joined by lines; the other datasets are open markers. Panel b: for
each dataset, the share of the run time that goes into the neighbour graph, the starting layout and the layout
optimization, for stock UMAP (new pipeline, default start) above our method. Panel a is also written on its own,
one text column wide. The median extra run time quoted in the text is written to ``results/tables/timing_numbers.tex``. Needs the measurements of ``pipeline.timing``.

    python -m pipeline.figures.timing
"""

import csv

import matplotlib.pyplot as plt
import numpy as np

from ..config import FIGURES, RUNS, TABLES
from .style import PALETTE, PAPER_WIDTH, paper_style

OUTPUT = FIGURES / "timing"
SERIES = [("umap_classic", "Stock UMAP, default settings (runs on one core)", ".45", "v"), ("umap", "Stock UMAP, new parallel optimizer", PALETTE[0], "o"),
          ("umap_spectral", "Stock UMAP, new parallel optimizer, spectral start", PALETTE[1], "s"),
          ("ours", "Temporal UMAP (ours: new parallel optimizer, spectral start, time term)", PALETTE[3], "D")]
STAGES = [("graph", "neighbour graph", PALETTE[0]), ("start", "starting layout", PALETTE[1]), ("layout", "layout optimization", PALETTE[3])]


def size_panel(ax, rows):
    sized = [row for row in rows if row["dataset"].startswith("WikiArt")]
    others = [row for row in rows if not row["dataset"].startswith("WikiArt")]
    for key, label, color, marker in SERIES:
        ax.plot([row["observations"] for row in sized], [row[f"{key}_seconds"] for row in sized], color=color, marker=marker, ms=3.5, lw=1.2, label=label)
        ax.plot([row["observations"] for row in others], [row[f"{key}_seconds"] for row in others], color=color, marker=marker, ms=3.5, ls="", mfc="white", mew=1)
    for row in others:  # named up and to the left of the slowest fit, clear of the curves; below it where two datasets are of one size
        name = row["dataset"].split(",")[0]
        place = dict(xytext=(-2, -5), ha="left", va="top") if name == "Go openings" else dict(xytext=(-5, 1), ha="right", va="bottom")
        ax.annotate(name, (row["observations"], max(row[f"{key}_seconds"] for key, *_ in SERIES)), textcoords="offset points", fontsize=5.5, color=".3", **place)
    ax.set(xscale="log", yscale="log", xlabel="Observations", ylabel="Seconds (500 epochs)")
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", bbox_to_anchor=(-.12, -.2), title="Joined points: random subsamples of the WikiArt dataset\nOpen points: the other datasets, each at its full size",
              title_fontsize=5.5, alignment="left", labelspacing=.3)


def stage_panel(ax, rows):
    order = sorted(rows, key=lambda row: row["observations"])
    at = np.arange(len(order), dtype=float)
    for offset, fit in ((-.19, "umap"), (.19, "ours")):
        left = np.zeros(len(order))
        total = np.array([sum(row[f"{fit}_{stage}_seconds"] for stage, *_ in STAGES) for row in order])
        for stage, label, color in STAGES:
            share = np.array([row[f"{fit}_{stage}_seconds"] for row in order]) / total
            ax.barh(at + offset, share, left=left, color=color, height=.34, label=label if fit == "ours" else None, edgecolor="white", linewidth=.5)
            left += share
        for position, row in zip(at + offset, order):
            ax.text(1.02, position, f"{'Stock UMAP' if fit == 'umap' else 'Ours'} {row[f'{fit}_seconds']:.1f} s", fontsize=5.5, va="center", color=".2", clip_on=False)
    ax.set(yticks=at, xlim=(0, 1), xlabel="Share of the run time")
    ax.set_yticklabels([row["dataset"].replace(" (all)", "") for row in order], fontsize=6)
    ax.invert_yaxis()
    ax.grid(False)
    ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.45, -.2), handlelength=1, columnspacing=1)


def write_numbers(rows):
    """The run-time numbers quoted in the text, as LaTeX macros: the extra run time of our method over stock UMAP in the
    same layout pipeline, in percent, over the datasets at their full size (WikiArt without its subsamples)."""
    full = [row for row in rows if not row["dataset"].startswith("WikiArt") or row["observations"] == max(r["observations"] for r in rows if r["dataset"].startswith("WikiArt"))]
    extra = [100 * (row["ours_seconds"] / row["umap_seconds"] - 1) for row in full]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "timing_numbers.tex").write_text(
        f"\\newcommand{{\\RuntimeCostMedian}}{{{np.median(extra):.0f}}}\n\\newcommand{{\\RuntimeCostDatasets}}{{{len(full)}}}\n")
    print(f"Extra run time over stock UMAP, percent: {', '.join(f'{value:.0f}' for value in extra)}; median {np.median(extra):.0f}")


def main():
    paper_style()
    with open(RUNS / "timing" / "timing.csv") as handle:
        rows = [{key: (value if key == "dataset" else float(value)) for key, value in row.items()} for row in csv.DictReader(handle)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_numbers(rows)
    fig, (left, right) = plt.subplots(1, 2, figsize=(PAPER_WIDTH, 4.1), gridspec_kw=dict(width_ratios=[1, 1.05], left=.07, right=.85, bottom=.32, top=.9, wspace=.5))
    size_panel(left, rows)
    left.set_title("a  Time against size", fontsize=8, fontweight="bold", loc="left", pad=14)
    stage_panel(right, rows)
    right.set_title("b  Where the time goes", fontsize=8, fontweight="bold", loc="left", pad=14)
    right.text(0, 1.02, "Stock UMAP with the new parallel optimizer (upper bars) and Temporal UMAP (lower bars)", transform=right.transAxes, fontsize=5.5, color=".3", va="bottom")
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"timing.{extension}", dpi=300)
    plt.close(fig)
    fig, alone = plt.subplots(figsize=(3.21, 3.4), gridspec_kw=dict(left=.15, right=.97, bottom=.36, top=.97))
    size_panel(alone, rows)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"timing_size.{extension}", dpi=300)
    plt.close(fig)
    print(f"Wrote {OUTPUT / 'timing.pdf'} and {OUTPUT / 'timing_size.pdf'}")


if __name__ == "__main__":
    main()
