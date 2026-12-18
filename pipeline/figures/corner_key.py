"""The small coordinate key in the lower left corner of a map, as drawn over the showcase and the Reddit figure
(the key of ``style`` also sets aside a margin for itself; this one is drawn over the map as it is)."""

import numpy as np
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox, IdentityTransform
import matplotlib.patheffects as effects


class CornerAxes(Artist):
    """A small L in the lower left corner of a map with the names of the two coordinates: it says what the
    directions mean and is not a scale.

    It is laid out when the figure is drawn, in print points, so that it has the same size whatever the shape of
    the axes. It takes no part in autoscaling.
    """

    def __init__(self, ax, x_label, y_label, fontsize=7, arm=10, inset=3):
        super().__init__()
        self.axes = ax
        self.set_figure(ax.figure)
        self.set_zorder(7)
        self.set_clip_on(False)
        self.labels = tuple(label.replace("UMAP x", "UMAP X").replace("UMAP y", "UMAP Y") for label in (x_label, y_label))
        self.fontsize, self.arm, self.inset = fontsize, arm, inset
        self.texts = []
        self.line = None

    def _layout(self, renderer):
        pt = renderer.points_to_pixels(1)
        arm, gap = self.arm * pt, 2 * pt
        common = dict(fontsize=self.fontsize, fontweight="bold", color="#171717", transform=IdentityTransform(), clip_on=False)
        self.texts = [Text(0, -gap, self.labels[0], ha="left", va="top", **common),
                      Text(-gap, 0, self.labels[1], rotation=90, ha="right", va="bottom", **common)]
        for text in self.texts:
            text.set_figure(self.figure)
            text.axes = self.axes
        vertices = np.array([[0, arm], [0, 0], [arm, 0]], dtype=float)
        bounds = Bbox.union([Bbox.from_extents(0, 0, arm, arm), *[text.get_window_extent(renderer) for text in self.texts]])
        offset = np.array([self.axes.bbox.x0, self.axes.bbox.y0]) + self.inset * pt - bounds.p0
        for text in self.texts:
            text.set_position(np.asarray(text.get_position()) + offset)
        vertices += offset
        self.line = Line2D(*vertices.T, color="#171717", linewidth=1.1, solid_capstyle="butt", solid_joinstyle="miter",
                           transform=IdentityTransform(), clip_on=False,
                           path_effects=[effects.withStroke(linewidth=2.4, foreground="white")])
        self.line.set_figure(self.figure)
        self.line.axes = self.axes
        return Bbox.from_extents(*(bounds.p0 + offset), *(bounds.p1 + offset)).padded(.75 * pt)

    def draw(self, renderer):
        if not self.get_visible():
            return
        self._layout(renderer)
        self.line.draw(renderer)
        for text in self.texts:
            text.draw(renderer)
        self.stale = False

    def get_window_extent(self, renderer=None):
        return self._layout(renderer or self.figure.canvas.get_renderer())

    def get_tightbbox(self, renderer=None):
        return self.get_window_extent(renderer)


def corner_axes(ax, x_label="UMAP X", y_label="UMAP Y"):
    """Add the coordinate key to a map."""
    return ax.add_artist(CornerAxes(ax, x_label, y_label))
