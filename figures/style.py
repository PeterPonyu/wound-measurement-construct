"""Shared style, data access and export of plotted values for the figures."""

import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Ellipse, FancyArrowPatch, Polygon

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
DATA = ROOT / "data"
OUT = HERE / "output"
VAL = OUT / "values"
VAL.mkdir(parents=True, exist_ok=True)
if not any(f.name == "Arial" for f in fm.fontManager.ttflist):
    mpl.rcParams["font.sans-serif"] = ["Liberation Sans", "DejaVu Sans"]
mpl.rcParams.update(
    {
        "font.family": ["Arial", "sans-serif"],
        "font.size": 7.2,
        "axes.titlesize": 7.8,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "legend.handlelength": 1.1,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.3,
        "axes.titlepad": 4,
        "axes.labelpad": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial",
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
    }
)
W = 6.9
CUT = 0.18429584801197052
HEAL, NON, DM, ND = (
    "#1F9382",
    "#E0812C",
    "#C2608F",
    "#7C78B8",
)  # healed, non-healed, diabetic intact, non-diabetic intact
GC = {"DFU-H": HEAL, "DFU-NH": NON, "DM": DM, "H": ND}
GN = {
    "DFU-H": "Healed ulcer",
    "DFU-NH": "Non-healed ulcer",
    "DM": "Intact, diabetic",
    "H": "Intact, non-diabetic",
}
CELL, BIOP, CHECK, GREY = (
    "#D9594C",
    "#EDB04A",
    "#1E4F86",
    "#B9BEC6",
)  # pooled cells, biopsies, the check, reference
LUP, CTL = "#B23A5E", "#6E93B5"
LIN = {
    "fibroblast": "#2E7DB8",
    "melanocyte": "#7B3F98",
    "pericyte_smc": "#9DB36F",
    "keratinocyte": "#E6AE4E",
    "endothelial": "#4FA69B",
    "lymphatic_ec": "#A7D6CD",
    "myeloid": "#CC5A4E",
    "t_cell": "#3F8C56",
    "b_plasma": "#EC92B6",
    "mast": "#A9825C",
    "sweat_gland": "#A3ABB6",
}
LN = {
    "fibroblast": "Fibroblast",
    "melanocyte": "Melanocyte",
    "pericyte_smc": "Mural",
    "keratinocyte": "Keratinocyte",
    "endothelial": "Endothelial",
    "lymphatic_ec": "Lymphatic",
    "myeloid": "Myeloid",
    "t_cell": "T cell",
    "b_plasma": "B/plasma",
    "mast": "Mast",
    "sweat_gland": "Sweat gland",
}


class Fig:
    """Axes placed in inches from the top left; letters are regular weight."""

    def __init__(s, n, h):
        s.n, s.h, s.f = n, h, plt.figure(figsize=(W, h))

    def ax(s, x, y, w, h, title=None, letter=None, lx=None, **k):
        a = s.f.add_axes([x / W, 1 - (y + h) / s.h, w / W, h / s.h], **k)
        if title:
            a.set_title(title, loc="left", x=0)
        if letter:
            s.f.text(
                (x - 0.38 if lx is None else lx) / W,
                1 - (y - 0.055) / s.h,
                letter,
                fontsize=9.5,
                va="bottom",
                ha="left",
            )
        return a

    def rec(s, panel, d):
        (d if isinstance(d, pd.DataFrame) else pd.DataFrame(d)).to_csv(
            VAL / f"Figure {s.n}{panel}.csv", index=False
        )

    def save(s):
        s.f.savefig(OUT / f"Figure{s.n}.pdf")
        s.f.savefig(OUT / f"Figure{s.n}.png", dpi=200)
        plt.close(s.f)
        print("Figure", s.n, "done")


def jit(n, w=0.12, seed=0):
    return np.random.default_rng(seed).uniform(-w, w, n)


def swarm(y, w=0.3, r=0.035):
    """Horizontal offsets that keep points of similar value apart; r is a fraction of the value range."""
    y = np.asarray(y, float)
    d = max(np.ptp(y) * r, 1e-9)
    x = np.zeros(len(y))
    done = []
    for i in np.argsort(y):
        for c in sorted(np.linspace(-w, w, 25), key=abs):
            if all(abs(y[i] - y[j]) > d or abs(c - x[j]) > w / 4.2 for j in done):
                x[i] = c
                break
        done.append(i)
    return x


def kde(v, grid, bw=None):
    from scipy.stats import gaussian_kde

    return gaussian_kde(v, bw)(grid)


def fmt_p(p):
    return f"p = {p:.2g}" if p < 0.01 else f"p = {p:.3f}".rstrip("0") if p < 0.1 else f"p = {p:.2f}"


def cells():
    c = pd.read_parquet(
        DATA / "cells.parquet",
        columns=[
            "gsm",
            "celltype",
            "topic_0",
            "sample_title",
            "patient_id",
            "group",
            "tissue_site",
            "role",
            "library_size",
        ],
    )
    return c[c.tissue_site.eq("foot")]
