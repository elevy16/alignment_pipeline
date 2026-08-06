"""Shared plotting style and the project colour palette.

One place for every colour so the figures across the three steps read as one set.

The categorical palette is Okabe-Ito, the standard colourblind-safe set for
scientific figures. It was checked with a palette validator: all six hues pass
the lightness band, chroma floor, colourblind separation (worst adjacent pair
dE 11.0 deutan) and normal-vision separation checks. Three of the six sit below
3:1 contrast against a white page, which is why every figure that uses them also
carries a legend or direct labels - identity is never colour-alone.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402


def apply_style():
    """Matplotlib defaults used by every figure in the pipeline."""
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    })


# --- categorical: the six physicochemical classes, in fixed order -------------
# Assigned in this order and never cycled or reassigned, so a class is the same
# colour in every figure of every step.
CLASS_COLORS = {
    "aliphatic": "#0072B2",   # blue
    "aromatic":  "#009E73",   # green
    "polar":     "#D55E00",   # vermillion
    "+charge":   "#CC79A7",   # pink
    "-charge":   "#E69F00",   # orange
    "special":   "#56B4E9",   # sky
}
GAP_COLOR = "#C9C9C9"  # state 0 is "no residue" - a neutral, not a category

# STATE_NAMES[i] is the name of class code i (see step2_binning.CLASS)
STATE_NAMES = ["gap", "aliphatic", "aromatic", "polar", "+charge", "-charge", "special"]
STATE_COLORS = [GAP_COLOR] + [CLASS_COLORS[n] for n in STATE_NAMES[1:]]

# --- single-series / structural colours --------------------------------------
INK = "#1f2933"          # primary line / bar colour when there is only one series
INK_SOFT = "#7b8794"     # secondary marks, reference lines
ACCENT = "#0072B2"       # the "kept" / highlighted colour
WARN = "#D55E00"         # cutoff lines, thresholds, "dropped"
FILL = "#c9dced"         # histogram fill (recessive, one hue)

# alignment-map colours: residue / '-' gap / '_' not-applicable
MAP_COLORS = ["#0072B2", "#D55E00", "#E69F00"]


def save(fig, path, quiet=False):
    """Save and close a figure; returns the path so callers can log it."""
    fig.savefig(path)
    plt.close(fig)
    if not quiet:
        print(f"    figure -> {path.name}")
    return path
