from style import *
from scipy.special import logit

F = Fig(3, 6.3)
f = F.f
c = cells()
fb = c[c.celltype.eq("fibroblast") & c.role.eq("discovery_foot")].copy()
fb["h"] = fb.topic_0 > CUT
sp = (
    fb.groupby(["sample_title", "patient_id", "group"])
    .agg(
        M=("topic_0", "mean"),
        W=("h", "mean"),
        n=("h", "size"),
        low=("topic_0", lambda v: v[v <= CUT].mean()),
        high=("topic_0", lambda v: v[v > CUT].mean()),
    )
    .reset_index()
)
pe = (
    fb.groupby(["patient_id", "group"])
    .agg(M=("topic_0", "mean"), W=("h", "mean"), n=("h", "size"))
    .reset_index()
)
assert len(sp) == 25 and len(pe) == 20 and sp.high.notna().sum() == 16
print(
    "rho",
    sp.M.corr(sp.W, "spearman"),
    pe.M.corr(pe.W, "spearman"),
    "low",
    sp.low.min(),
    sp.low.max(),
    "high",
    sp.high.min(),
    sp.high.max(),
)
sz = lambda n: 7 + n / 38
# A
a = F.ax(0.5, 0.3, 1.72, 1.72, "Mean and fraction", "A", lx=0.02)
a.scatter(sp.M, sp.W, s=sz(sp.n), color=sp.group.map(GC), alpha=0.8, ec="white", lw=0.5, zorder=3)
a.scatter(pe.M, pe.W, marker="+", s=20, color="black", lw=0.7, zorder=4)
a.set_xlim(-0.01, 0.5)
a.set_ylim(-0.03, 0.92)
a.set_xlabel("Fibroblast mean M")
a.set_ylabel("Above-cut fraction W")
a.legend(
    handles=[
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=4.6,
            color=GC[g],
            mew=0,
            label={"DFU-H": "Healed", "DFU-NH": "Non-healed", "H": "Non-diabetic"}[g],
        )
        for g in ("DFU-H", "DFU-NH", "H")
    ]
    + [plt.Line2D([], [], marker="+", ls="", ms=4.5, color="black", mew=0.7, label="Person")],
    loc="upper left",
)
F.rec("A", sp)
# B
b = F.ax(2.78, 0.3, 1.72, 1.72, "Bin means", "B", lx=2.36)
for col, mk in (("high", "o"), ("low", "s")):
    q = sp[sp[col].notna()]
    b.scatter(q.W, q[col], s=sz(q.n), marker=mk, color=q.group.map(GC), alpha=0.8, ec="white", lw=0.5)
for v, l in ((fb.topic_0[fb.h].mean(), "Above cut, 16"), (fb.topic_0[~fb.h].mean(), "Below cut, 25")):
    b.axhline(v, color="black", lw=0.6, ls=(0, (2, 2)))
    b.text(0.16 if v > 0.3 else 0.12, v + (0.012 if v > 0.3 else 0.1), l, ha="left", va="bottom")
b.set_xlabel("Above-cut fraction W")
b.set_ylabel("Mean loading in the bin")
b.set_xlim(-0.03, 0.92)
b.set_ylim(0, 0.68)
# C, D
v = pd.read_csv(RES / "variance_share_by_cut.csv")
e7 = pd.read_csv(RES / "variance_shares.csv").set_index("population")
d = F.ax(5.08, 0.3, 1.7, 0.5, "Variance at the cut", "C", lx=4.62)
for i, (k, l) in enumerate((("specimens_25", "Specimens"), ("people_20", "People"))):
    x = 0
    for col, cc in (("prevalence", CHECK), ("within_bin", NON), ("twice_covariance", "#A9C4DE")):
        w = 100 * e7.loc[k, col]
        d.barh(i, w, 0.72, left=x, color=cc, lw=0)
        x += w
    d.text(
        e7.loc[k, "prevalence"] * 50,
        i,
        f"{100 * e7.loc[k, 'prevalence']:.0f}%",
        color="white",
        ha="center",
        va="center",
    )
d.set_yticks([0, 1], ["Specimens", "People"])
d.set_ylim(1.5, -0.5)
d.set_xlim(0, 100)
d.tick_params(axis="y", length=0)
d.set_xticks([0, 50, 100])
d.legend(
    handles=[
        Rectangle((0, 0), 1, 1, fc=k, label=l)
        for k, l in ((CHECK, "Prevalence"), (NON, "Bins"), ("#A9C4DE", "Shared"))
    ],
    ncol=3,
    loc="upper left",
    bbox_to_anchor=(-0.3, -0.28),
    handlelength=0.8,
    handleheight=0.8,
    columnspacing=0.8,
)
F.rec("C", e7.reset_index())
g = F.ax(5.08, 1.42, 1.7, 0.6, "Share across cuts", "D", lx=4.62)
g.axvspan(0.08, 0.4, color="#EDF1F6", lw=0)
for u, cc, mk in (("people", CHECK, "o"), ("specimens", "#6FA4D6", "s")):
    q = v[v.unit.eq(u)].sort_values("cut")
    g.plot(q.cut, 100 * q.prevalence, color=cc, lw=1, marker=mk, ms=2.6, mew=0, label=u.capitalize())
g.axvline(CUT, color="black", lw=0.6, ls=(0, (2, 2)))
g.set_ylim(0, 100)
g.set_xlim(0.03, 0.62)
g.set_yticks([0, 50, 100])
g.set_ylabel("Prevalence (%)")
g.set_xlabel("Cut")
g.legend(loc="lower left")
F.rec("D", v)
# E ridges
o = fb.groupby("sample_title").topic_0.median().sort_values().index
r = F.ax(0.5, 2.52, 3.85, 3.35, "Loadings per specimen", "E", lx=0.02)
gr = np.linspace(-2.45, 0, 260)
lk = sp.set_index("sample_title")
step = 1
for i, s in enumerate(o):
    y = kde(np.log10(fb.topic_0[fb.sample_title.eq(s)]), gr, 0.16)
    y = 1.9 * y / y.max()
    z = 200 - 2 * i
    cc = GC[lk.group[s]]
    r.fill_between(gr, i, i + y, color=cc, alpha=0.72, lw=0, zorder=z)
    r.plot(gr, i + y, color="white", lw=0.7, zorder=z + 1)
    r.plot(gr[[0, -1]], [i, i], color=cc, lw=0.4, zorder=z)
    r.text(0.05, i + 0.28, f"{100 * lk.W[s]:.0f}%", va="center", fontsize=6.6)
    r.text(0.42, i + 0.28, f"{lk.n[s]:,}", va="center", ha="right", fontsize=6.6)
r.axvline(np.log10(CUT), color="black", lw=0.6, ls=(0, (2, 2)), zorder=300, ymax=0.985)
r.set_yticks(np.arange(len(o)) + 0.28, o, fontsize=6.6)
r.tick_params(axis="y", length=0)
r.set_xlim(-2.45, 0)
r.set_ylim(-0.2, len(o) + 1.5)
r.set_xticks([-2, -1, np.log10(0.5), 0], ["0.01", "0.1", "0.5", "1"])
r.set_xlabel("Topic 0 loading")
r.spines["left"].set_visible(False)
r.text(0.12, len(o) + 0.9, "W", ha="center")
r.text(0.42, len(o) + 0.9, "Cells", ha="right")
F.rec("E", fb.groupby("sample_title").topic_0.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).reset_index())
# F constructions
D = pd.read_csv(RES / "continuous_draws.csv")
p1 = pd.read_csv(RES / "continuous_scores.csv").set_index("setting")
SH = pd.read_csv(RES / "check1_shapes.csv")
for nm_, cl_ in (("own skew", "skew-normal, fitted"), ("own skew 2", "Johnson SU, fitted")):
    sk = SH[cl_]
    D[nm_] = sk
    p1.loc[nm_] = [
        sk.median(),
        sk.quantile(0.025),
        sk.quantile(0.975),
        (sk >= sp.M.corr(sp.W, "spearman") - 1e-12).mean(),
    ]
h = F.ax(5.5, 2.52, 1.0, 3.35, "Continuous scores", "F", lx=4.98)
ob = sp.M.corr(sp.W, "spearman")
L = [
    "SD 0.5",
    "SD 0.75",
    "SD 1.0",
    "SD 1.25",
    "SD 1.5",
    "Own\nSD",
    "Own SD,\ncentre",
    "Own\nskew 1",
    "Own\nskew 2",
]
for i, k in enumerate(D.columns):
    q = D[k].to_numpy()
    bw = h.violinplot([q], [i], widths=0.88, vert=False, showextrema=False, points=150)["bodies"][0]
    bw.set(facecolor="#A9C4DE" if i < 5 else CHECK, alpha=1, edgecolor="none")
    h.scatter(np.median(q), i, s=10, color="black" if i < 5 else "white", zorder=4, lw=0)
    h.text(
        1.015,
        i,
        f"{100 * p1.share_reaching_observed[k]:.0f}%"
        if p1.share_reaching_observed[k] > 0.03 or i == 0
        else "2.5%",
        va="center",
        ha="left",
    )
h.axvline(ob, color=CELL, lw=1)
h.set_yticks(range(9), L)
h.set_ylim(8.6, -0.6)
h.set_xlim(0.8, 1)
h.set_xticks([0.8, 0.9, 1], ["0.8", "0.9", "1"])
h.set_xlabel("Correlation of M and W")
F.rec("F", p1.reset_index())
F.save()
