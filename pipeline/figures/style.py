"""What the figures share: the paper's fonts and sizes, the class colours, the map panels and the export.

The look is the stylesheet and the Roboto Condensed fonts of the ``opinionated`` package; sizes are in print
points for a figure set at the full text width.
"""

from importlib.util import find_spec
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox, IdentityTransform

from ..config import FIGURES

PAPER_WIDTH = 210 / 25.4 - 1.6  # inches: A4 with margins of 0.8 inches, so the figures are not scaled in the paper
PALETTE = np.array(plt.get_cmap("tab10").colors)
# Resolution of the point clouds in the PDFs, chosen so that a panel is about 1,100 pixels wide or more and stays
# sharp when enlarged several times: PDF_DPI for figures with many small panels, PDF_DPI_LARGE for figures whose
# panels are a quarter of the text width or wider.
PDF_DPI, PDF_DPI_LARGE = 1200, 800
SMALL_IMAGE = 1_000_000  # pixels; smaller images (the typeset formula of the schematic) are no point clouds and keep their transparency
JPEG_QUALITY = 80  # of those images; point clouds are large at any setting, and this keeps a figure at a few megabytes


def paper_style():
    """Apply the stylesheet and fonts of the installed ``opinionated`` package, with the paper's font sizes."""
    spec = find_spec("opinionated")  # read from the package's folder: importing it would download further fonts
    if spec is None:
        raise ImportError("The figures need the 'opinionated' package (pip install opinionated)")
    package = Path(spec.origin).parent
    # The fonts that come with the package take precedence over a system installation of the same name.
    font_manager.fontManager.ttflist[:] = [entry for entry in font_manager.fontManager.ttflist if entry.name != "Roboto Condensed"]
    for font in sorted((package / "fonts").glob("RobotoCondensed-*.ttf")):
        font_manager.fontManager.addfont(font)
    plt.style.use(package / "data/opinionated_rc.mplstyle")
    matplotlib.rcParams.update({"font.family": ["Roboto Condensed", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5, "axes.titlepad": 6,
                                "axes.labelsize": 7.5, "axes.labelpad": 3, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                                "legend.title_fontsize": 7.5, "grid.linewidth": .5, "pdf.fonttype": 42})


def save_pdf(fig, path, dpi=PDF_DPI):
    """Write the figure as a PDF in which only the point clouds are images (at `dpi`); text and lines stay vector.

    Matplotlib stores such an image without loss and with a second image for its transparency, which makes a figure
    of this resolution several times too large. The point clouds lie on the white of the page, so each image is
    merged with its transparency onto white and stored as a JPEG instead.
    """
    import io

    import pikepdf
    from PIL import Image
    fig.savefig(path, dpi=dpi)
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        for item in pdf.objects:
            if not (isinstance(item, pikepdf.Stream) and item.get("/Subtype") == "/Image" and item.get("/ColorSpace") == "/DeviceRGB" and "/SMask" in item):
                continue
            shape = int(item.Height), int(item.Width)
            if shape[0] * shape[1] < SMALL_IMAGE:
                continue
            colour = np.frombuffer(item.read_bytes(), np.uint8).reshape(*shape, 3).astype(np.float32)
            opacity = np.frombuffer(item.SMask.read_bytes(), np.uint8).reshape(*shape, 1).astype(np.float32) / 255
            merged = io.BytesIO()
            Image.fromarray((colour * opacity + 255 * (1 - opacity)).round().astype(np.uint8)).save(merged, "JPEG", quality=JPEG_QUALITY, subsampling=0, optimize=True)
            item.write(merged.getvalue(), filter=pikepdf.Name.DCTDecode)
            for key in ("/DecodeParms", "/SMask"):
                if key in item:
                    del item[key]
        pdf.save(path)


def save(fig, name, pdf_dpi=PDF_DPI, png_dpi=220):
    """Write ``results/figures/<name>.pdf`` and ``.png``."""
    path = FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    save_pdf(fig, path.with_suffix(".pdf"), pdf_dpi)
    fig.savefig(path.with_suffix(".png"), dpi=png_dpi)
    plt.close(fig)
    print(f"Wrote {path}.pdf and .png", flush=True)


def scatter(ax, z, colors, size=.8):
    """The points of a map, at one opacity for every method."""
    ax.scatter(*z.T, c=colors, s=size, alpha=.8, linewidths=0, rasterized=True)
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(.06)


def map_style(ax):
    """A map has no ticks and no frame: its coordinates have no units."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def label_colors(labels, maximum=8):
    """One colour per point and the legend handles: the `maximum` most frequent classes get a colour (digits are
    kept in numeric order), the other classes are grey, and so are unassigned points (label "NA")."""
    values, counts = np.unique(labels, return_counts=True)
    ordered = values[np.argsort(-counts)]
    if all(str(value).isdigit() for value in values):
        ordered = np.array(sorted(values, key=int))
    selected = list(ordered[:maximum])
    colors = np.array([[.76, .77, .78] if value == "NA" else PALETTE[selected.index(value)] if value in selected else [.63, .65, .67] for value in labels])
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=".77" if value == "NA" else PALETTE[index], markersize=3.5,
                          label="Unassigned" if value == "NA" else value.replace("_", " ")) for index, value in enumerate(selected)]
    if len(ordered) > maximum:
        handles.append(plt.Line2D([], [], marker="o", linestyle="", color=".65", markersize=3.5, label="Other"))
    return colors, handles


class CornerAxes(Artist):
    """A small L in the lower left corner of a panel with the names of the two coordinates: which way they run,
    not a scale. It is laid out when the figure is drawn, so it has the same size in print whatever the panel's
    limits and aspect."""

    def __init__(self, ax, x_label, y_label, fontsize=7, arm=10):
        super().__init__()
        self.axes = ax
        self.set_figure(ax.figure)
        self.set_gid("map-coordinate-key")  # by this name the time grid of ``temporal_umap`` keeps its labels clear of the key
        self.set_zorder(7)
        self.set_clip_on(False)
        self.labels, self.fontsize, self.arm = (x_label, y_label), fontsize, arm

    def _layout(self, renderer):
        """The line, the two names and the box around them, in pixels of this renderer."""
        point = renderer.points_to_pixels(1)
        arm, gap = self.arm * point, 2 * point
        x, y = self.axes.bbox.x0, self.axes.bbox.y0
        common = dict(fontsize=self.fontsize, fontweight="bold", color="#171717", transform=IdentityTransform(), clip_on=False)
        texts = [Text(x, y - gap, self.labels[0], ha="left", va="top", **common),
                 Text(x - gap, y, self.labels[1], rotation=90, ha="right", va="bottom", **common)]
        line = Line2D([x, x, x + arm], [y + arm, y, y], color="#171717", linewidth=1.1, solid_capstyle="butt", solid_joinstyle="miter",
                      transform=IdentityTransform(), clip_on=False, path_effects=[effects.withStroke(linewidth=2.4, foreground="white")])
        for artist in (line, *texts):
            artist.set_figure(self.figure)
            artist.axes = self.axes
        bounds = Bbox.union([Bbox.from_extents(x, y, x + arm, y + arm), *[text.get_window_extent(renderer) for text in texts]])
        return line, texts, bounds.padded(.75 * point)

    def draw(self, renderer):
        line, texts, _ = self._layout(renderer)
        line.draw(renderer)
        for text in texts:
            text.draw(renderer)
        self.stale = False

    def get_window_extent(self, renderer=None):
        return self._layout(renderer or self.figure.canvas.get_renderer())[2]

    def get_tightbbox(self, renderer=None):
        return self.get_window_extent(renderer)


def corner_axes(ax, x_label="UMAP X", y_label="UMAP Y", fontsize=7):
    """Name the coordinates of a map in its lower left corner. The plot area gives up a thin strip on the left and
    at the bottom for the two names, so that they stay inside the panel."""
    panel = ax.get_position(original=True).frozen()
    width, height = ax.figure.get_size_inches() * 72
    gutter = fontsize + 4
    ax.set_position([panel.x0 + gutter / width, panel.y0 + gutter / height, panel.width - gutter / width, panel.height - gutter / height])
    return ax.add_artist(CornerAxes(ax, x_label, y_label, fontsize=fontsize))
