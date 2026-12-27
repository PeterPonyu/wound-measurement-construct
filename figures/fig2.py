from style import *
from scipy.stats import mannwhitneyu

F = Fig(2, 6.72)
C34 = pd.read_csv(RES / "simulated_checks3_4.csv")
L = pd.read_csv(RES / "lupus_people.csv")
Q = pd.read_parquet(RES / "lupus_ratios.parquet")
A = pd.read_csv(RES / "lupus_attribution.csv")
J = pd.read_csv(RES / "simulated_checks_together.csv")
DS = [(1, 7), (2, 7), (1, 25), (2, 25)]
NAMES = {
    (1, 7): "7 v 4\n1 biopsy",
    (2, 7): "7 v 4\n2 biopsies",
    (1, 25): "25 v 15\n1 biopsy",
    (2, 25): "25 v 15\n2 biopsies",
}
LIGHT = "#7FB0DA"


def rows(a, vals, label):
    """One line per design; vals maps a unit to four percentages."""
    for i in range(4):
        v = [vals[k][1][i] for k in vals]
        a.plot([min(v), max(v)], [i, i], color="#DDE0E5", lw=1.4, zorder=0)
    for k, (cc, v, mk) in vals.items():
        a.scatter(v, range(4), s=25, color=cc, lw=0, marker=mk, zorder=3, label=k)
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
a = F.ax(0.68, 0.52, 1.18, 1.42, None, "A", lx=0.02)
a.set_title("One topic", loc="left", x=0)
a.set_position(a.get_position())
rows(
    a,
    {
        "Cells": (CELL, [nul.sig_cells[d] for d in DS], "o"),
        "Biopsies": (BIOP, [nul.sig_biopsies[d] for d in DS], "s"),
        "Patients": (LIGHT, [nul.sig_patients[d] for d in DS], "D"),
    },
    True,
)
b = F.ax(2.0, 0.52, 1.18, 1.42, "Best of 15 topics", None)
rows(
    b,
    {
        "Cells": (CELL, [g.cells_sig[d] for d in DS], "o"),
        "Biopsies": (BIOP, [g.biopsies_sig[d] for d in DS], "s"),
        "Patients": (LIGHT, [g.patients_sig[d] for d in DS], "D"),
        "Patients, search calibrated": (CHECK, [g.calibrated_sig[d] for d in DS], "D"),
    },
    False,
)
hd, lb = b.get_legend_handles_labels()
F.f.legend(
    hd,
    lb,
    ncol=4,
    loc="upper left",
    bbox_to_anchor=(0.66 / W, 1 - 0.03 / F.h),
    columnspacing=0.9,
    handletextpad=0.1,
)
F.rec(
    "A",
    pd.concat(
        [
            nul.reset_index().assign(topic="fixed"),
            g.reset_index()[
                ["biopsies", "n1", "cells_sig", "biopsies_sig", "patients_sig", "calibrated_sig", "both_sig"]
            ].assign(topic="best of 15"),
        ]
    ),
)
# B power
G = pd.read_csv(RES / "simulated_detection.csv")
c = F.ax(3.78, 0.52, 1.12, 1.42, "Power", "B", lx=3.36)
q = C34[C34.n1.eq(25)].groupby("auc").sig_patients.mean() * 100
c.plot(q.index, q, color=CHECK, lw=1.4, marker="o", ms=4.2, mec="white", mew=0.4)
c.plot(G.auc, 100 * G.detected, color=LIGHT, lw=1.4, marker="o", ms=3.4, mec="white", mew=0.3)
x80 = np.interp(0.8, G.detected, G.auc)
c.plot([0.5, x80, x80], [80, 80, 0], color="black", lw=0.6, ls=(0, (2, 2)))
c.set_xlim(0.49, 1.0)
c.set_ylim(0, 103)
c.set_xticks([0.5, 0.75, 1], ["0.5", "0.75", "1"])
c.set_xlabel("True patient AUC")
c.set_ylabel("Detected (%)")
c.text(0.61, 60, "25 v 15", ha="center")
c.text(0.83, 13, "7 v 4", ha="left")
F.rec(
    "B",
    pd.concat(
        [G.assign(design="7 v 4"), q.rename("detected").div(100).reset_index().assign(design="25 v 15")]
    ),
)
# C check 1
k = pd.concat([pd.read_csv(RES / "simulated_check1.csv"), pd.read_csv(RES / "simulated_check1_skewed.csv")])
k["d"] = k.rho - k.null_p95
d = F.ax(5.62, 0.52, 1.18, 1.42, "State calls", "C", lx=5.08)
for i, s in enumerate(("continuous", "continuous_skewed", "two_state")):
    v = k.d[k.kind.eq(s)].clip(-0.075, 0.05)
    vv = d.violinplot([v], [i], widths=0.9, showextrema=False, points=200)["bodies"][0]
    vv.set(facecolor=["#A9CBE6", "#4E86BC", "#F0B08A"][i], alpha=1, edgecolor="none")
    hit = v > 0
    d.scatter(i + jit(hit.sum(), 0.2, i), v[hit], s=3.5, color="black", lw=0)
    d.text(i, 0.043, f"{100 * (k[k.kind.eq(s)].check_state).mean():.0f}%", ha="center", va="bottom")
d.axhline(0, color="black", lw=0.6)
d.set_xticks([0, 1, 2], ["Even", "Skewed", "Two\nstates"])
d.set_ylim(-0.075, 0.05)
d.set_yticks([-0.05, 0, 0.05], ["−0.05", "0", "0.05"])
d.set_ylabel("Correlation minus limit", labelpad=1)
F.rec("C", k)
# D check 2
g2 = pd.read_csv(RES / "simulated_check2.csv")
e = F.ax(0.5, 2.62, 2.2, 1.4, "Driver genes", "D", lx=0.02)
xx = 0
ticks = []
for lv in ("faint", "weak", "strong"):
    s0 = xx
    for s in ("continuous", "two_state"):
        for _, r in g2[g2.drivers.eq(lv) & g2.kind.eq(s)].iterrows():
            mk = "o" if s == "continuous" else "s"
            e.plot(
                [xx - 0.2, xx + 0.2],
                [10 * r.decoder_drivers, 10 * r.attribution_drivers],
                color="#D3D7DE",
                lw=1.6,
                zorder=0,
            )
            e.scatter(xx - 0.2, 10 * r.decoder_drivers, s=17, marker=mk, color=NON, lw=0, zorder=3)
            e.scatter(xx + 0.2, 10 * r.attribution_drivers, s=17, marker=mk, color=CHECK, lw=0, zorder=4)
            xx += 1
        xx += 0.5
    ticks.append(((s0 + xx - 1.5) / 2, lv.capitalize()))
    xx += 1.1
e.set_xticks(*zip(*ticks))
e.tick_params(axis="x", length=0)
e.set_ylim(-0.7, 10.9)
e.set_yticks([0, 5, 10])
e.set_ylabel("Drivers in top ten genes")
e.set_xlabel("Driver strength in the decoder")
e.legend(
    handles=[
        plt.Line2D([], [], marker="o", ls="", ms=4.4, color=q_, mew=0, label=l)
        for q_, l in ((NON, "Decoder"), (CHECK, "Attribution"))
    ],
    loc="lower right",
    bbox_to_anchor=(1.0, 0.3),
)
F.rec("D", g2)
# E, F searches
for j, (sc, lt, x, ti) in enumerate(
    (("whole blood", "E", 3.2, "Whole blood"), ("monocytes", "F", 5.14, "Monocytes"))
):
    h = F.ax(x, 2.62, 1.66, 1.4, ti, lt, lx=x - 0.4 if j == 0 else x - 0.24)
    q = Q[Q.scope.eq(sc)]
    for s in range(3):
        v = q.ratio[q.seed.eq(s) & q.kind.eq("relabelled")]
        cnt, bb = np.histogram(v, np.arange(1, 2.4, 0.02))
        h.stairs(100 * cnt / len(v), bb, fill=True, color=["#C9CED6", "#A9B1BD", "#8A95A5"][s], alpha=0.55)
        ob = q.ratio[q.seed.eq(s) & q.kind.eq("observed")].to_numpy()
        h.scatter(ob, np.full(15, -2.6 - 2.3 * s), s=8, color="#9CB9D3", lw=0)
        h.scatter(ob.max(), -2.6 - 2.3 * s, s=22, color=LUP, lw=0, zorder=4)
    h.axhline(0, color="black", lw=0.6)
    h.set_xlim(0.58, 2.32)
    h.set_ylim(-8.9, 20)
    h.set_yticks([0, 10, 20])
    h.set_xlabel("Lupus / control ratio")
    if j == 0:
        h.set_ylabel("Relabellings (%)")
    h.annotate(
        "Selected topic",
        (q.ratio[q.kind.eq("observed")].max(), -1.2),
        xytext=(1.62 if j == 0 else 1.78, 7),
        ha="center",
        arrowprops=dict(arrowstyle="-", lw=0.5),
    )
    F.rec(lt, q.groupby(["seed", "kind"]).ratio.describe(percentiles=[0.5, 0.95]).reset_index())


def groups(ax, frame, col, yl):
    for i, (gname, cc) in enumerate(((False, CTL), (True, LUP))):
        v = frame[col][frame.lupus.eq(gname)].to_numpy()
        ax.scatter(i + swarm(v, 0.36, 0.02), v, s=7, color=cc, lw=0, alpha=0.9)
        ax.plot([i - 0.34, i + 0.34], [np.mean(v)] * 2, color="black", lw=1.3)
    ax.set_xticks([0, 1], ["Control", "Lupus"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(yl)
    x, y = (frame[col][frame.lupus.eq(k_)] for k_ in (True, False))
    u = mannwhitneyu(x, y).statistic / len(x) / len(y)
    ax.text(0.5, 1.0, f"AUC {u:.2f}", transform=ax.transAxes, ha="center", va="top")
    return u


one = L[L.scope.eq("whole blood") & L.seed.eq(0)]
mo = L[L.scope.eq("monocytes")]
y0 = 4.72
h = F.ax(0.5, y0, 0.88, 1.5, "Monocyte share", "G", lx=0.02)
groups(h, one, "monocyte_fraction", "Share of blood cells")
h.set_ylim(0, 0.7)
i_ = F.ax(1.78, y0, 0.88, 1.5, "Blood topic")
groups(i_, one, "M", "Mean loading in monocytes")
i_.set_ylim(0.45, 0.86)
k_ = F.ax(3.1, y0, 0.88, 1.5, "Monocyte topic", "H", lx=2.7)
groups(k_, mo[mo.seed.eq(0)], "M", "Mean loading in monocytes")
k_.set_ylim(0, 0.325)
F.rec("G", one)
F.rec("H", mo)
at = A[A.scope.eq("monocytes")]
mm = (
    at.groupby("gene")
    .agg(v=("attribution", "mean"), s=("seed", "size"), ifn=("interferon_alpha", "first"))
    .query("s==3")
    .sort_values("v", ascending=False)
    .head(12)
)
p = F.ax(4.62, y0, 0.92, 1.5, "Leading genes", "I", lx=4.04)
yy = np.arange(len(mm))
p.barh(yy, mm.v, 0.74, color=[LUP if q else "#AEB7C2" for q in mm.ifn], lw=0)
for s, q in at[at.gene.isin(mm.index)].groupby("seed"):
    p.scatter(q.attribution, [list(mm.index).index(z) for z in q.gene], s=4, color="black", lw=0, zorder=3)
p.set_yticks(yy, mm.index, fontsize=6.5)
p.set_ylim(len(mm) - 0.4, -0.6)
p.set_xlabel("Attribution")
p.set_xticks([0, 0.01, 0.02], ["0", "0.01", "0.02"])
p.tick_params(axis="y", length=0)
p.legend(
    handles=[
        Rectangle((0, 0), 1, 1, fc=LUP, label="IFN-α set"),
        Rectangle((0, 0), 1, 1, fc="#AEB7C2", label="Other"),
    ],
    loc="lower right",
    handlelength=0.8,
    handleheight=0.8,
)
F.rec("I", at)
# J how many people
N = pd.read_csv(RES / "people_needed.csv")
s = F.ax(6.0, y0, 0.82, 1.5, "People needed", "J", lx=5.62)
q = N[N.kind.eq("lupus") & N.n1.eq(N.n0)]
for sd, z in q.groupby("seed"):
    s.plot(z.n1, 100 * z.detected, color=LUP, lw=1, alpha=0.8, marker="o", ms=2.8, mew=0)
z = N[N.kind.eq("null")]
s.scatter(z.n1, 100 * z.detected, s=6, color=CTL, lw=0)
z = N[N.n0.eq(4) & N.n1.eq(7)]
s.scatter([5.5] * 3, 100 * z.detected, marker="D", s=13, color="black", lw=0, zorder=4)
s.axhline(80, color="black", lw=0.6, ls=(0, (2, 2)))
s.axhline(5, color="black", lw=0.6, ls=(0, (2, 2)))
s.set_xlim(2, 31)
s.set_ylim(0, 103)
s.set_xticks([10, 20, 30])
s.set_xlabel("People per group")
s.set_ylabel("Detected (%)", labelpad=1)
s.text(8.2, 31, "7 v 4", va="center")
s.text(30, 11, "Controls", ha="right")
F.rec("J", N)
F.save()
