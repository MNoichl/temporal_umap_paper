"""The WikiArt showcase: our map of all 76,536 dated WikiArt paintings, time running across the page.

Points are coloured by art movement. Grey lines are the year guides of the time grid, fitted to the finished map.
Fifteen hand-picked famous paintings and eight typical ones (one from each of the densest spots of the map) are
shown as thumbnails next to their points. Typical paintings are only taken from artists who died by 1955 or from
before 1850, so that every picture shown is in the public domain where copyright lasts 70 years after death.

Needs
  data/processed/wikiart/dataset.npz                  the prepared dataset (block 1)
  runs/fits/wikiart/ours.npz                          our fit of the comparison (python -m pipeline.fit)
  data/raw/wikiart/*.parquet                the downloaded WikiArt files, for the pictures
  pipeline/datasets/wikiart_artist_deaths.json        death years of the artists (pipeline.datasets.wikiart_artist_deaths)

    python -m pipeline.figures.showcase

Writes results/figures/showcase/wikiart_showcase.pdf and .png.
"""

import io
import json
from pathlib import Path

import numpy as np

from ..config import DATA, FIGURES, layout
from .corner_key import corner_axes
from .style import PAPER_WIDTH, PDF_DPI_LARGE, map_style, paper_style, save_pdf

RAW = Path("data/raw/wikiart")
DEATHS = Path(__file__).resolve().parents[1] / "datasets/wikiart_artist_deaths.json"
OUTPUT = FIGURES / "showcase"
# Typical paintings are only drawn for artists who died by this year. The death years come from Wikidata; a few
# names it does not find are given here.
LAST_DEATH = 1955
MORE_DEATHS = {"Paul Klee": 1940, "Francis Picabia": 1953, "Yves Tanguy": 1955, "Nicolas de Stael": 1955, "Wols": 1951, "John Singer Sargent": 1925,
               "Felix Vallotton": 1925, "Edouard Vuillard": 1940, "Mikalojus Ciurlionis": 1911, "Honore Daumier": 1879, "Albrecht Durer": 1528,
               "Jean Auguste Dominique Ingres": 1867, "Diego Velazquez": 1660, "Jean-Leon Gerome": 1904}
# The famous paintings drawn in the figure. WikiArt file name: (artist, title) as printed under the thumbnail.
FAMOUS = {
    "30629.jpg": ("Van Eyck", "Arnolfini Portrait"), "54563.jpg": ("Leonardo", "Mona Lisa"),
    "44277.jpg": ("Bruegel", "Hunters in the Snow"), "101686.jpg": ("Rembrandt", "The Night Watch"),
    "45810.jpg": ("Vermeer", "Girl with a Pearl Earring"), "21957.jpg": ("Goya", "The Third of May 1808"),
    "86372.jpg": ("Friedrich", "Wanderer above the Sea of Fog"), "41450.jpg": ("Hokusai", "The Great Wave"),
    "8396.jpg": ("Monet", "Impression, Sunrise"), "52390.jpg": ("Van Gogh", "The Starry Night"),
    "4864.jpg": ("Munch", "The Scream"), "96779.jpg": ("Klimt", "The Kiss"),
    "952.jpg": ("Kandinsky", "Composition VIII"), "94876.jpg": ("Mondrian", "Composition with Red, Blue and Yellow"),
    "53178.jpg": ("Wood", "American Gothic"),
}
TYPICAL = 8  # how many typical paintings join them
YEAR_GUIDES = [1500, 1600, 1700, 1800, 1850, 1875, 1900, 1925, 1950, 1975]
# WikiArt's styles folded into eight movements; everything else is "Other".
MOVEMENTS = {
    "Renaissance": ["Early Renaissance", "High Renaissance", "Northern Renaissance", "Mannerism (Late Renaissance)"],
    "Baroque and Rococo": ["Baroque", "Rococo"],
    "Neoclassicism and Romanticism": ["Neoclassicism", "Romanticism", "Academicism", "Orientalism"],
    "Realism": ["Realism", "Naturalism", "Social Realism", "Regionalism", "American Realism", "Socialist Realism", "New Realism"],
    "Impressionism and Post-Impressionism": ["Impressionism", "Post-Impressionism", "Pointillism", "Neo-Impressionism", "Luminism", "Cloisonnism"],
    "Symbolism and Art Nouveau": ["Symbolism", "Art Nouveau (Modern)", "Art Deco"],
    "Expressionism and Fauvism": ["Expressionism", "Fauvism", "Neo-Expressionism"],
    "Cubism, Surrealism and abstraction": ["Cubism", "Surrealism", "Abstract Art", "Abstract Expressionism", "Art Informel", "Color Field Painting",
        "Lyrical Abstraction", "Minimalism", "Concretism", "Op Art", "Tachisme", "Suprematism", "Constructivism", "Neoplasticism", "Futurism",
        "Analytical Cubism", "Synthetic Cubism", "Hard Edge Painting", "Magic Realism", "Action painting", "Cubo-Futurism", "Dada"],
}
OTHER = (.72, .73, .75)
GUIDE = "#59646c"


def movement(styles):
    lookup = {style: name for name, members in MOVEMENTS.items() for style in members}
    return np.array([lookup.get(style, "Other") for style in styles])


def pictures(names):
    """The pictures of the named paintings, read from the downloaded WikiArt files."""
    import pyarrow.parquet as pq
    from PIL import Image
    paths = sorted(RAW.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"The WikiArt parquet files are missing from {RAW}")
    found = {}
    for path in paths:
        for row in pq.read_table(path, columns=["filename", "image"], filters=[("filename", "in", list(names))]).to_pylist():
            found[row["filename"]] = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    return [found[name] for name in names]


def representatives(points, features, taken, count, allowed, radius=.13, apart=.8, clear=.45):
    """Picks one typical painting from each of the `count` densest spots of the map (positions in inches).

    Spots are taken densest first, at least `apart` inches from each other and `clear` inches from the positions in `taken`.
    The painting shown is the one whose features are closest to the mean of all paintings within `radius` of the spot,
    among those marked in `allowed`; a spot without an allowed painting is passed over.
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    near = tree.query_ball_point(points, radius)
    chosen = []
    for index in np.argsort([-len(members) for members in near]):
        others = np.concatenate([taken, points[chosen]]) if chosen else taken
        limits = np.r_[np.full(len(taken), clear), np.full(len(chosen), apart)]
        if (np.hypot(*(others - points[index]).T) >= limits).all():
            members = np.array(near[index])
            distance = np.where(allowed[members], np.linalg.norm(features[members] - features[members].mean(0), axis=1), np.inf)
            if not np.isfinite(distance.min()):
                continue
            chosen.append(int(members[np.argmin(distance)]))
            if len(chosen) == count:
                break
    return np.array(chosen)


def place(anchors, sizes, thumbs, points, bounds, reach=2.4, step=.05, crowd=.05, crossing=1.5, rounds=5):
    """Puts one box per anchor close to it, on a part of the map with few points, without overlaps. All in inches.

    Each box takes the position that minimises distance to its anchor, plus `crowd` inches per map point it would cover,
    plus `crossing` inches for every other leader line or box that its leader line crosses and every leader line that
    runs through it. Boxes are placed in turn and then re-placed `rounds` times with the others held fixed.
    `thumbs` gives, per box, the picture inside it as (x offset, y offset, width, height); the leader line runs from the
    anchor to the nearest point of the picture. Returns the lower left corners of the boxes.
    """
    along = np.linspace(0, 1, 25)[:, None]
    side = lambda p, q, r: (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    ends = np.full((len(anchors), 2), np.nan)
    (x_low, x_high), (y_low, y_high) = bounds
    counts, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=[np.arange(x_low, x_high + step, step), np.arange(y_low, y_high + step, step)])
    total = np.pad(counts.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    cell = lambda v, low, size: np.clip(np.round((v - low) / step).astype(int), 0, size)
    offsets = np.arange(-reach, reach + step / 2, step)
    dx, dy = [grid.ravel() for grid in np.meshgrid(offsets, offsets)]
    corners = np.full((len(anchors), 2), np.nan)
    for sweep in range(rounds + 1):
        for k in np.argsort(anchors[:, 1]):
            w, h = sizes[k]
            x0, y0 = anchors[k, 0] + dx - w / 2, anchors[k, 1] + dy - h / 2
            inside = (x0 >= x_low) & (x0 + w <= x_high) & (y0 >= y_low) & (y0 + h <= y_high)
            i0, i1, j0, j1 = cell(x0, x_low, counts.shape[0]), cell(x0 + w, x_low, counts.shape[0]), cell(y0, y_low, counts.shape[1]), cell(y0 + h, y_low, counts.shape[1])
            covered = total[i1, j1] - total[i0, j1] - total[i1, j0] + total[i0, j0]
            # Distance from the anchor to the box (zero if the box covers it); a box must not cover any anchor.
            gap = np.hypot(np.maximum(np.maximum(x0 - anchors[k, 0], anchors[k, 0] - x0 - w), 0), np.maximum(np.maximum(y0 - anchors[k, 1], anchors[k, 1] - y0 - h), 0))
            free = inside.copy()
            for other in range(len(anchors)):
                free &= ~((anchors[other, 0] > x0 - .06) & (anchors[other, 0] < x0 + w + .06) & (anchors[other, 1] > y0 - .06) & (anchors[other, 1] < y0 + h + .06))
                if other != k and np.isfinite(corners[other, 0]):
                    ox, oy, (ow, oh) = corners[other, 0], corners[other, 1], sizes[other]
                    free &= (x0 >= ox + ow) | (x0 + w <= ox) | (y0 >= oy + oh) | (y0 + h <= oy)
            tx, ty, tw, th = thumbs[k]
            end = np.clip(anchors[k, 0], x0 + tx, x0 + tx + tw), np.clip(anchors[k, 1], y0 + ty, y0 + ty + th)
            # Sample points along this box's leader line, one row per sample and one column per candidate position.
            lx, ly = anchors[k, 0] + along * (end[0] - anchors[k, 0]), anchors[k, 1] + along * (end[1] - anchors[k, 1])
            crossings = np.zeros(len(x0))
            for other in range(len(anchors)):
                if other == k or not np.isfinite(corners[other, 0]):
                    continue
                ox, oy, (ow, oh) = corners[other, 0], corners[other, 1], sizes[other]
                crossings += ((lx > ox) & (lx < ox + ow) & (ly > oy) & (ly < oy + oh)).any(0)
                a, b = anchors[other], ends[other]
                sx, sy = a[0] + along * (b[0] - a[0]), a[1] + along * (b[1] - a[1])
                crossings += ((sx > x0) & (sx < x0 + w) & (sy > y0) & (sy < y0 + h)).any(0)
                crossings += (side(a, b, anchors[k]) * side(a, b, end) < 0) & (side(anchors[k], end, a) * side(anchors[k], end, b) < 0)
            cost = np.where(free, gap + crowd * covered + crossing * crossings, np.inf)
            best = int(np.argmin(cost))
            if np.isfinite(cost[best]):
                corners[k] = x0[best], y0[best]
                ends[k] = end[0][best], end[1][best]
    if np.isnan(corners).any():
        raise ValueError("No free position for some thumbnails; raise `reach` or shrink them.")
    return corners


def year_guides(ax, z, time, top):
    """The time grid of the map: cross lines as the package draws them, year lines at full strength.

    A year line is drawn where paintings lie near it (beyond that the grid merely extrapolates) and is carried
    straight up from there to its year at the top edge of the map.
    """
    from temporal_umap.grid import build_grid, draw_grid
    grid, _ = build_grid(z, time, values=YEAR_GUIDES)
    draw_grid(ax, {**grid, "decades": []}, labels=False)
    lines = []
    for curve in grid["decades"]:
        line, support = np.asarray(curve["xy"]), np.asarray(curve["support"])
        line = line[support > .25] if (support > .25).sum() > 2 else line
        lines.append(line[np.argsort(line[:, 1])])
    tops = [line[-1, 0] for line in lines]  # where each year line meets the top edge
    for curve, line in zip(grid["decades"], lines):
        line = np.vstack([line, [line[-1, 0], top]])
        # The year is written to the right of its line, or to the left if the next line is too close for that.
        tight = any(0 < other - line[-1, 0] < .033 * np.ptp(z[:, 0]) for other in tops)
        ax.text(line[-1, 0], top, curve["label"] + " " if tight else " " + curve["label"], fontsize=6.5, color=GUIDE,
                ha="right" if tight else "left", va="top", zorder=3)
        ax.plot(line[:, 0], line[:, 1], color=GUIDE, lw=.5, alpha=.62, zorder=2, scalex=False, scaley=False)


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paper_style()
    with np.load(DATA / "wikiart" / "dataset.npz") as data:
        time, year, styles, names = data["time"], data["year"], data["label"].astype(str), data["entity_id"].astype(str)
        features, artists = data["X"], data["artist"].astype(str)
    z = layout("wikiart", "Ours")
    groups = movement(styles)
    palette = np.array(plt.get_cmap("tab10").colors)[[0, 1, 2, 3, 4, 5, 6, 9]]  # skips the palette's grey, which is close to that of "Other"
    colors = np.array([palette[list(MOVEMENTS).index(group)] if group in MOVEMENTS else OTHER for group in groups])

    # The map: time (its first coordinate) runs across the page.
    width, height = PAPER_WIDTH, 5.5
    left, right, bottom, top = .005, .995, .085, .995
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    order = np.random.default_rng(0).permutation(len(z))
    ax.scatter(z[order, 0], z[order, 1], s=.65, c=colors[order], alpha=.8, linewidths=0, rasterized=True)
    low, high = np.quantile(z[:, 1], [.002, .998])
    pad = (high - low) * .2  # empty room above and below, where thumbnails can sit beside their part of the map
    ax.set(xlim=(z[:, 0].min() - .4, z[:, 0].max() + .4), ylim=(low - pad, high + pad))
    map_style(ax)
    year_guides(ax, z, time, high + pad)
    corner_axes(ax, "Time", "UMAP y")

    # The paintings shown. Positions are in inches from the lower left corner of the figure from here on.
    points = fig.transFigure.inverted().transform(ax.transData.transform(z)) * [width, height]
    deaths = {**{name: death for name, (death, _) in json.loads(DEATHS.read_text()).items()}, **MORE_DEATHS}
    death = np.array([deaths.get(artist.strip(), 9999) for artist in artists])
    # A painting dated after its artist's death year means the name matched someone else; such paintings are not used.
    free = ((death <= LAST_DEATH) & (year <= death)) | (year < 1850)
    shown = np.array([int(np.where(names == name)[0][0]) for name in FAMOUS])
    typical = representatives(points, features, points[shown], TYPICAL, free)
    picks = np.concatenate([shown, typical])
    anchors = points[picks]
    images = pictures(names[picks])
    # Famous paintings get a larger thumbnail and two caption lines, typical ones a smaller thumbnail and one line.
    is_famous = np.arange(len(picks)) < len(shown)
    captions, margin = np.where(is_famous, .19, .1), .025
    areas = np.where(is_famous, .2, .13) * .8
    shapes = np.array([[np.sqrt(area * ratio), np.sqrt(area / ratio)] for area, ratio in zip(areas, (np.clip(image.width / image.height, .6, 1.7) for image in images))])
    labels = [("%s, %d\n%s" % (FAMOUS[names[index]][0], year[index], FAMOUS[names[index]][1])) if famous else f"{artists[index].split()[-1]}, {year[index]}"
              for famous, index in zip(is_famous, picks)]
    # The box used for placement holds the picture, its caption (width estimated from the longest line) and a small margin.
    text_width = np.array([max(map(len, label.split("\n"))) for label in labels]) * np.where(is_famous, 4.4, 4) * .47 / 72
    boxes = np.column_stack([np.maximum(shapes[:, 0], text_width) + 2 * margin, shapes[:, 1] + captions + 2 * margin])
    inner = np.column_stack([(boxes[:, 0] - shapes[:, 0]) / 2, margin + captions, shapes])
    # Room is kept for the corner axes at the bottom and for the year labels at the top.
    corners = place(anchors, boxes, inner, points, ((left * width, right * width), (bottom * height + .3, top * height - .14)),
                    crowd=.05 * min(1, 12000 / len(z)))
    for k, image in enumerate(images):
        index, (w, h) = picks[k], shapes[k]
        x0, y0 = corners[k, 0] + inner[k, 0], corners[k, 1] + inner[k, 1]
        thumb = fig.add_axes([x0 / width, y0 / height, w / width, h / height], zorder=4)
        thumb.imshow(image, interpolation="lanczos", aspect="auto")
        thumb.set(xticks=[], yticks=[])
        for spine in thumb.spines.values():
            spine.set(color=colors[index], lw=1.2 if is_famous[k] else .8)
        fig.text((x0 + w / 2) / width, (y0 - .02) / height, labels[k], fontsize=4.4 if is_famous[k] else 4, color=".15", ha="center", va="top", linespacing=1.05,
                 weight="bold" if is_famous[k] else "normal", bbox=dict(facecolor="white", edgecolor="none", alpha=.75, pad=.6), zorder=6)
        edge = (np.clip(anchors[k, 0], x0, x0 + w), np.clip(anchors[k, 1], y0, y0 + h))
        fig.add_artist(plt.Line2D([edge[0] / width, anchors[k, 0] / width], [edge[1] / height, anchors[k, 1] / height], color=".1", lw=.45, transform=fig.transFigure, zorder=3))
        ax.scatter([z[index, 0]], [z[index, 1]], s=15 if is_famous[k] else 8, facecolors=[colors[index]], edgecolors="k", linewidths=.6, zorder=5)

    handles = [plt.Line2D([], [], marker="o", linestyle="", color=palette[i], markersize=3.8, label=name) for i, name in enumerate(MOVEMENTS)]
    handles.append(plt.Line2D([], [], marker="o", linestyle="", color=OTHER, markersize=3.8, label="Other"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .002), ncol=5, frameon=False, fontsize=5.6,
               columnspacing=1, handletextpad=.3, labelspacing=.3)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "wikiart_showcase.png", dpi=260)
    save_pdf(fig, OUTPUT / "wikiart_showcase.pdf", PDF_DPI_LARGE)
    plt.close(fig)
    print("Typical paintings:", "; ".join(f"{artists[i]}, {year[i]} ({styles[i]})" for i in typical))
    print("Wrote", OUTPUT / "wikiart_showcase.pdf")


if __name__ == "__main__":
    figure()
