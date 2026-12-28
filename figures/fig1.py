"""Figure 1: the four checks, and what they catch in simulated cohorts."""

from style import *

F = Fig(1, 4.98)
# ---- A: the four checks
a = F.ax(0.12, 0.22, 6.7, 2.3, None, "A", lx=0.02)
F.f.text(0.3 / W, 1 - 0.165 / F.h, "Four checks", fontsize=7.8, va="bottom")
a.set_xlim(0, 6.7)
a.set_ylim(2.3, 0)
a.axis("off")
x0, cw = 0.72, 1.49
tint = ["#E3EEF7", "#FBEFD9", "#E0F1EE", "#F0E6F3"]
deep = ["#2E7DB8", "#D08A1D", "#1F9382", "#7B3F98"]
rows = [
    (
        "Input",
        1.22,
        [
            "Cell scores and a cut",
            "Model and a reference",
            "Scores and person labels",
            "All programmes, outcomes",
        ],
    ),
    (
        "Output",
        1.5,
        [
            "Variance shares by cut",
            "Ranked genes, perturbation",
            "Effect with interval",
            "p of the best of k",
        ],
    ),
    (
        "Warning",
        1.78,
        [
            "Share moves with the cut",
            "Naming genes carry little",
            "Effect fades at person level",
            "Relabelled data match it",
        ],
    ),
    (
        "Blind spot",
        2.06,
        [
            "Cannot prove a state",
            "Topic without the signal",
            "Few people, low power",
            "Composition effects pass",
        ],
    ),
]
for i, t in enumerate(["1  Decompose", "2  Attribute", "3  Aggregate", "4  Calibrate"]):
    x = x0 + i * (cw + 0.005)
    a.add_patch(
        FancyBboxPatch(
            (x + 0.03, 0.04),
            cw - 0.07,
            2.2,
            boxstyle="round,pad=0,rounding_size=.07",
            fc=tint[i],
            ec=deep[i],
            lw=0.7,
        )
    )
    a.text(x + 0.11, 0.17, t, fontsize=8, va="center")
    for _, y, s in rows:
        a.text(x + cw / 2 - 0.005, y + 0.02, s[i], ha="center", va="center", fontsize=6.6)
for n, y, _ in rows:
    a.text(0.66, y + 0.02, n, ha="right", va="center", fontsize=7.2)
for y in (1.36, 1.64, 1.92):
    for i in range(4):
        x = x0 + i * (cw + 0.005)
        a.plot([x + 0.1, x + cw - 0.11], [y, y], color=deep[i], lw=0.4, alpha=0.5)


def curve(x, lo, w, y0, h, fun, **k):
    g = np.linspace(0, 1, 120)
    return x + lo + g * w, y0 - h * fun(g)


x = x0 + 0.15
g = np.linspace(0, 1, 200)
d = 0.95 * np.exp(-(((g - 0.16) / 0.085) ** 2)) + 0.33 * np.exp(-(((g - 0.68) / 0.15) ** 2))
X = x + g * 1.15
Y = 1.02 - 0.62 * d
a.fill_between(X[g <= 0.42], Y[g <= 0.42], 1.02, color="#A9CBE6", lw=0)
a.fill_between(X[g >= 0.42], Y[g >= 0.42], 1.02, color=deep[0], lw=0)
a.plot(X, Y, color="black", lw=0.7)
a.plot([x + 0.42 * 1.15] * 2, [0.4, 1.04], color="black", lw=0.8, ls=(0, (2, 1.5)))
x = x0 + (cw + 0.005) + 0.2
b = x + 0.5
a.plot([b, b], [0.36, 1.06], color="black", lw=0.7)
for k, v in enumerate([0.62, 0.43, 0.33, 0.22, 0.05, -0.03, -0.2, -0.3]):
    y = 0.385 + k * 0.084
    a.add_patch(Rectangle((min(b, b + v), y), abs(v), 0.058, fc=deep[1] if v > 0 else "#7FA8C9", ec="none"))
x = x0 + 2 * (cw + 0.005) + 0.12
r = np.random.default_rng(3)
for k in range(3):
    cx, cy = x + 0.2, 0.47 + k * 0.23
    p = r.normal(0, 0.052, (22, 2))
    a.scatter(
        cx + p[:, 0] * 1.5, cy + p[:, 1], s=2.2, color=["#1F9382", "#1F9382", "#E0812C"][k], lw=0, alpha=0.85
    )
    a.add_patch(Ellipse((x + 0.62, cy), 0.19, 0.12, fc="#F4C9B4", ec="black", lw=0.5))


def person(x, y, c, s=1):
    a.add_patch(Circle((x, y - 0.085 * s), 0.043 * s, fc=c, ec="none"))
    a.add_patch(
        FancyBboxPatch(
            (x - 0.058 * s, y - 0.03 * s),
            0.116 * s,
            0.15 * s,
            boxstyle=f"round,pad=0,rounding_size={0.045 * s}",
            fc=c,
            ec="none",
        )
    )


person(x + 1.1, 0.58, HEAL, 1.15)
person(x + 1.1, 0.95, NON, 1.15)
for y1, y2 in ((0.47, 0.57), (0.70, 0.6), (0.93, 0.94)):
    a.annotate(
        "",
        (x + 0.98, y2),
        (x + 0.74, y1),
        arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", mutation_scale=5, shrinkA=0, shrinkB=0),
    )
for y in (0.47, 0.7, 0.93):
    a.annotate(
        "",
        (x + 0.5, y),
        (x + 0.36, y),
        arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", mutation_scale=5, shrinkA=0, shrinkB=0),
    )
x = x0 + 3 * (cw + 0.005) + 0.16
h = [0.05, 0.2, 0.46, 0.78, 0.95, 0.8, 0.6, 0.42, 0.27, 0.17, 0.1, 0.05]
for k, v in enumerate(h):
    a.add_patch(
        Rectangle(
            (x + k * 0.096, 1.04 - 0.6 * v), 0.085, 0.6 * v, fc=deep[3] if k > 4 else "#CFB6DA", ec="none"
        )
    )
a.plot([x + 4.92 * 0.096] * 2, [0.36, 1.06], color="black", lw=0.9)
a.plot([x - 0.02, x + 1.17], [1.04, 1.04], color="black", lw=0.6)
# ---- B-E: simulated cohorts
C34 = pd.read_csv(RES / "simulated_checks3_4.csv")
J = pd.read_csv(RES / "simulated_checks_together.csv")
LIGHT = "#7FB0DA"
Y, H = 3.2, 1.32
DS = [(1, 7), (2, 7), (1, 25), (2, 25)]
NAMES = {
    (1, 7): "7 v 4\n1 biopsy",
    (2, 7): "7 v 4\n2 biopsies",
    (1, 25): "25 v 15\n1 biopsy",
    (2, 25): "25 v 15\n2 biopsies",
}


def rows(a, vals, label):
    """One line per design; vals maps a unit to four percentages."""
    for i in range(4):
        v = [vals[k][1][i] for k in vals]
        a.plot([min(v), max(v)], [i, i], color="#DDE0E5", lw=1.4, zorder=0)
    for k, (cc, v, mk) in vals.items():
        a.scatter(v, range(4), s=22, color=cc, lw=0, marker=mk, zorder=3, label=k)
    a.axvline(5, color="black", lw=0.6, ls=(0, (2, 2)))
    a.set_xscale("log")
    a.set_xlim(2.4, 135)
    a.set_xticks([5, 20, 100], ["5", "20", "100"])
    a.minorticks_off()
    a.set_ylim(3.5, -0.5)
    a.set_xlabel("False claims (%)")
    a.set_yticks(range(4), [NAMES[d] for d in DS] if label else [])
    a.tick_params(axis="y", length=0)


nul = (
    C34[C34.auc.eq(0.5)].groupby(["biopsies", "n1"])[["sig_cells", "sig_biopsies", "sig_patients"]].mean()
    * 100
)
g = J[J.auc.eq(0.5)].set_index(["biopsies", "n1"]) * 100
b0 = F.ax(0.66, Y, 0.92, H, "One topic", "B", lx=0.02)
rows(
    b0,
    {
        "Cells": (CELL, [nul.sig_cells[d] for d in DS], "o"),
        "Biopsies": (BIOP, [nul.sig_biopsies[d] for d in DS], "s"),
        "Patients": (LIGHT, [nul.sig_patients[d] for d in DS], "D"),
    },
    True,
)
b = F.ax(1.7, Y, 0.92, H, "Best of 15")
rows(
    b,
    {
        "Cells": (CELL, [g.cells_sig[d] for d in DS], "o"),
        "Biopsies": (BIOP, [g.biopsies_sig[d] for d in DS], "s"),
        "Patients (check 3)": (LIGHT, [g.patients_sig[d] for d in DS], "D"),
        "Patients, search calibrated (checks 3 and 4)": (CHECK, [g.calibrated_sig[d] for d in DS], "D"),
    },
    False,
)
hd, lb = b.get_legend_handles_labels()
F.f.legend(
    hd,
    lb,
    ncol=4,
    loc="upper left",
    bbox_to_anchor=(0.6 / W, 1 - 2.72 / F.h),
    columnspacing=0.9,
    handletextpad=0.1,
)
F.rec(
    "B",
    pd.concat(
        [
            nul.reset_index().assign(topic="fixed"),
            g.reset_index()[
                ["biopsies", "n1", "cells_sig", "biopsies_sig", "patients_sig", "calibrated_sig", "both_sig"]
            ].assign(topic="best of 15"),
        ]
    ),
)
G = pd.read_csv(RES / "simulated_detection.csv")
c = F.ax(3.14, Y, 0.92, H, "Power", "C", lx=2.76)
q = C34[C34.n1.eq(25)].groupby("auc").sig_patients.mean() * 100
c.plot(q.index, q, color=CHECK, lw=1.4, marker="o", ms=4.2, mec="white", mew=0.4)
c.plot(G.auc, 100 * G.detected, color=LIGHT, lw=1.4, marker="o", ms=3.4, mec="white", mew=0.3)
x80 = np.interp(0.8, G.detected, G.auc)
c.plot([0.5, x80, x80], [80, 80, 0], color="black", lw=0.6, ls=(0, (2, 2)))
c.set_xlim(0.49, 1.0)
c.set_ylim(0, 103)
c.set_xticks([0.5, 0.75, 1], ["0.5", "0.75", "1"])
c.set_xlabel("True patient AUC")
c.set_ylabel("Detected (%)", labelpad=1)
c.text(0.505, 66, "25 v 15", ha="left")
c.text(0.815, 13, "7 v 4", ha="left")
F.rec(
    "C",
    pd.concat(
        [G.assign(design="7 v 4"), q.rename("detected").div(100).reset_index().assign(design="25 v 15")]
    ),
)
k = pd.concat([pd.read_csv(RES / "simulated_check1.csv"), pd.read_csv(RES / "simulated_check1_skewed.csv")])
k["d"] = k.rho - k.null_p95
d = F.ax(4.66, Y, 0.92, H, "State calls", "D", lx=4.14)
for i, s in enumerate(("continuous", "continuous_skewed", "two_state")):
    v = k.d[k.kind.eq(s)].clip(-0.075, 0.05)
    vv = d.violinplot([v], [i], widths=0.9, showextrema=False, points=200)["bodies"][0]
    vv.set(facecolor=["#A9CBE6", "#4E86BC", "#F0B08A"][i], alpha=1, edgecolor="none")
    hit = v > 0
    d.scatter(i + jit(hit.sum(), 0.2, i), v[hit], s=3, color="black", lw=0)
    d.text(i, 0.042, f"{100 * (k[k.kind.eq(s)].check_state).mean():.0f}%", ha="center", va="bottom")
d.axhline(0, color="black", lw=0.6)
d.set_xticks([0, 1, 2], ["Even", "Skewed", "Two\nstates"], fontsize=6.6)
d.set_ylim(-0.075, 0.05)
d.set_yticks([-0.05, 0, 0.05], ["−0.05", "0", "0.05"])
d.set_ylabel("Correlation minus limit", labelpad=1)
F.rec("D", k)
g2 = pd.read_csv(RES / "simulated_check2.csv")
e = F.ax(6.0, Y, 0.86, H, "Driver genes", "E", lx=5.68)
for i, lv in enumerate(("faint", "weak", "strong")):
    for j, (col, cc) in enumerate((("decoder_drivers", NON), ("attribution_drivers", CHECK))):
        for v, m in (10 * g2[g2.drivers.eq(lv)][col]).round().astype(int).value_counts().items():
            e.scatter(i + (j - 0.5) * 0.46, v, s=17 * m**0.75, color=cc, lw=0, zorder=3)
            e.text(
                i + (j - 0.5) * 0.46,
                v - 0.04,
                str(m),
                ha="center",
                va="center",
                fontsize=5.4,
                color="white" if m > 1 else "none",
                zorder=4,
            )
e.set_xticks(range(3), ["Faint", "Weak", "Strong"], fontsize=6.5)
e.set_xlim(-0.55, 2.55)
e.tick_params(axis="x", length=0)
e.set_ylim(-1.1, 11.2)
e.set_yticks([0, 5, 10])
e.set_ylabel("Drivers in top ten", labelpad=1)
e.set_xlabel("Driver strength")
e.legend(
    handles=[
        plt.Line2D([], [], marker="o", ls="", ms=4, color=q_, mew=0, label=l)
        for q_, l in ((NON, "Decoder"), (CHECK, "Attribution"))
    ],
    loc="center right",
    bbox_to_anchor=(1.08, 0.5),
    handletextpad=0.1,
)
F.rec("E", g2)
F.save()
