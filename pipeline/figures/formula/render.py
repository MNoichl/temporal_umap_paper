"""Typeset loss.tex with XeLaTeX and write it as loss.png: black on a transparent ground, cropped to the formula.

    python pipeline/figures/formula/render.py

Only needed when the formula changes: loss.png is kept in the repository, so that the figures need neither LaTeX
nor PyMuPDF. Needs xelatex (with the package unicode-math) and the Python package ``pymupdf``.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

HERE = Path(__file__).parent
DPI = 1200
MARGIN = 30  # pixels of empty space kept around the formula


def main():
    with tempfile.TemporaryDirectory() as build:
        # Run in this folder, where the font file lies; only the products go to the temporary folder.
        subprocess.run(["xelatex", "-interaction=nonstopmode", f"-output-directory={build}", "loss.tex"], cwd=HERE, check=True, capture_output=True)
        pixels = page_pixels(Path(build) / "loss.pdf")
    inked = np.argwhere(pixels[:, :, 3] > 0)
    (top, left), (bottom, right) = inked.min(0) - MARGIN, inked.max(0) + MARGIN + 1
    Image.fromarray(pixels[max(top, 0):bottom, max(left, 0):right]).save(HERE / "loss.png")
    print(f"Wrote {HERE / 'loss.png'}")


def page_pixels(pdf):
    """The first page as an array (height, width, 4) of red, green, blue and opacity."""
    picture = pymupdf.open(pdf)[0].get_pixmap(dpi=DPI, alpha=True)
    return np.frombuffer(picture.samples, np.uint8).reshape(picture.height, picture.width, 4).copy()


if __name__ == "__main__":
    main()
