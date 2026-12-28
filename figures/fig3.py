"""Figure 3: what the foot-skin score counts."""

from style import *
import matplotlib.patheffects as pe_

F = Fig(3, 7.4)
f = F.f
c = cells()
foot = c[c.celltype.eq("fibroblast")]
al = c[c.role.eq("discovery_foot")]
fb = al[al.celltype.eq("fibroblast")].copy()
fb["h"] = fb.topic_0 > CUT
halo = [pe_.withStroke(linewidth=1.8, foreground="white")]
cm = mpl.colors.LinearSegmentedColormap.from_list(
    "t", ["#E4E6EA", "#F3C98B", "#DE6E4B", "#8E2A5B", "#3A1650"]
)
# A every foot specimen: composition, and fibroblast loadings beneath
t = pd.read_csv(RES / "specimens.csv")
t["o"] = t.g.map({"DFU-H": 0, "DFU-NH": 1, "DM": 2, "H": 3})
t["pm"] = t.groupby("p").M.transform("max")
t = t.sort_values(["o", "pm", "p", "sample_title"], ascending=[True, False, True, True]).reset_index(
    drop=True
)
pos, x, lastp, lastg = [], 0, None, None
for p, gg in zip(t.p, t.g):
    x += 0 if lastp is None else (1.9 if gg != lastg else 0.9 if p == lastp else 1.18)
    pos.append(x)
    lastp, lastg = p, gg
xl = (-0.8, pos[-1] + 0.8)
b = F.ax(0.56, 0.3, 5.36, 0.98, None, "A", lx=0.02)
b.set_title("Foot specimens", loc="left", x=0, pad=8)
base = np.zeros(len(t))
for l in LIN:
    b.bar(pos, t[l], 0.86, bottom=base, color=LIN[l], lw=0, label=LN[l])
    base += t[l].to_numpy()
b.set_xticks([])
b.set_ylim(0, 1)
b.set_xlim(*xl)
b.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
b.set_ylabel("Share of cells")
b.spines["bottom"].set_visible(False)
for p, q in t.groupby("p"):
    if len(q) > 1:
        u = [pos[i] for i in q.index]
        b.plot([u[0] - 0.3, u[-1] + 0.3], [1.035] * 2, color="black", lw=0.9, clip_on=False)
hd, lb = b.get_legend_handles_labels()
b.legend(
    hd,
    lb,
    loc="upper left",
    bbox_to_anchor=(1.01, 1.12),
    handlelength=0.8,
    handleheight=0.8,
    labelspacing=0.22,
    fontsize=6.6,
)
v = F.ax(0.56, 1.36, 5.36, 1.0)
gr = np.linspace(-2.6, 0, 220)
for i, s in enumerate(t.sample_title):
    y = np.log10(foot.topic_0[foot.sample_title.eq(s)].to_numpy())
    k = kde(y, gr, 0.16)
    k = 0.43 * k / k.max()
    cc = GC[t.g[i]]
    keep = (gr >= y.min() - 0.05) & (gr <= y.max() + 0.05)
    v.fill_betweenx(gr[keep], pos[i] - k[keep], pos[i] + k[keep], color=cc, lw=0, alpha=0.85)
    v.plot(
        [pos[i] - 0.36, pos[i] + 0.36], [np.log10(t.M[i])] * 2, color="black", lw=1.1, solid_capstyle="butt"
    )
v.axhline(np.log10(CUT), color="black", lw=0.6, ls=(0, (2, 2)), zorder=0)
v.set_xlim(*xl)
v.set_ylim(-2.6, 0)
v.set_yticks([-2, -1, 0], ["0.01", "0.1", "1"])
v.set_ylabel("Fibroblast loading")
v.set_xticks(pos, t.sample_title, rotation=90, fontsize=6.4)
v.tick_params(axis="x", length=0)
v.spines["bottom"].set_visible(False)
for gg in GC:
    q = [pos[i] for i in np.flatnonzero(t.g.eq(gg))]
    v.add_patch(
        Rectangle(
            (q[0] - 0.43, -0.335),
            q[-1] - q[0] + 0.86,
            0.035,
            transform=mpl.transforms.blended_transform_factory(v.transData, v.transAxes),
            fc=GC[gg],
            clip_on=False,
        )
    )
    v.text(
        np.mean([q[0], q[-1]]),
        -0.365,
        {"DFU-H": "Healed", "DFU-NH": "Non-healed", "DM": "Intact, diabetic", "H": "Intact, non-diabetic"}[
            gg
        ],
        transform=mpl.transforms.blended_transform_factory(v.transData, v.transAxes),
        ha="center",
        va="top",
        fontsize=6.8,
    )
v.legend(
    handles=[
        plt.Line2D([], [], color="black", lw=1.1, label="Mean M"),
        plt.Line2D([], [], color="black", lw=0.6, ls=(0, (2, 2)), label="Cut"),
    ],
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    handlelength=1.3,
)
F.rec("A", t.drop(columns=["o", "pm"]))
# B, C embeddings
u = pd.read_parquet(RES / "discovery_umap.parquet")
r = np.random.default_rng(1).permutation(len(u))
y3 = 3.16
h3 = 1.72
a = F.ax(0.1, y3, 1.92, h3, None, "B", lx=0.02)
a.set_title("Lineages", loc="left", x=0.1)
a.scatter(u.x.iloc[r], u.y.iloc[r], s=0.4, c=u.celltype.iloc[r].map(LIN), lw=0, rasterized=True)
a.axis("off")
d = F.ax(2.08, y3, 1.92, h3, None, "C", lx=2.02)
d.set_title("Topic 0 loading", loc="left", x=0.1)
o = np.argsort(u.topic_0.to_numpy())
s = d.scatter(
    u.x.iloc[o], u.y.iloc[o], s=0.4, c=u.topic_0.iloc[o], cmap=cm, vmin=0, vmax=0.8, lw=0, rasterized=True
)
d.axis("off")
cb = F.ax(4.0, y3 + 0.06, 0.06, 0.5)
f.colorbar(s, cax=cb, ticks=[0, 0.4, 0.8])
cb.tick_params(length=1.5)
dy = {"melanocyte": 1.9, "lymphatic_ec": -2.0, "mast": -1.1, "sweat_gland": 1.2, "b_plasma": -1.6}
for l in LIN:
    q = u[u.celltype.eq(l)]
    h2, xe, ye = np.histogram2d(q.x, q.y, 40)
    i, j = np.unravel_index(h2.argmax(), h2.shape)
    a.text(xe[i], ye[j] + dy.get(l, 0), LN[l], ha="center", va="center", fontsize=6.4, path_effects=halo)
for l in ("fibroblast", "melanocyte"):
    q = u[u.celltype.eq(l)]
    h2, xe, ye = np.histogram2d(q.x, q.y, 40)
    i, j = np.unravel_index(h2.argmax(), h2.shape)
    d.text(
        xe[i] - (3.2 if l == "fibroblast" else 0),
        ye[j] + dy.get(l, 1.5),
        LN[l],
        ha="center",
        va="center",
        fontsize=6.4,
        path_effects=halo,
    )
# D loading by lineage
m = al.groupby("celltype").topic_0.mean().sort_values()
e = F.ax(5.04, y3, 1.76, 1.56, "Loading by lineage", "D", lx=4.38)
for i, l in enumerate(m.index):
    w = al.topic_0[al.celltype.eq(l)]
    q = w.quantile([0.1, 0.25, 0.75, 0.9]).to_numpy()
    e.plot([q[0], q[3]], [i, i], color=LIN[l], lw=1.1, alpha=0.55, solid_capstyle="butt")
    e.plot([q[1], q[2]], [i, i], color=LIN[l], lw=4.2, solid_capstyle="butt", alpha=0.75)
    sp = al[al.celltype.eq(l)].groupby("gsm").topic_0.agg(["mean", "size"])
    sp = sp["mean"][sp["size"] >= 10]
    e.scatter(
        sp, np.full(len(sp), i) + jit(len(sp), 0.28, i), s=4, color=LIN[l], ec="white", lw=0.25, zorder=3
    )
    e.scatter(m[l], i, marker="D", s=17, color="black", zorder=5, lw=0)
e.axvline(CUT, color="black", lw=0.6, ls=(0, (2, 2)))
e.set_yticks(range(len(m)), [LN[l] for l in m.index])
e.set_xscale("log")
e.set_xlim(0.0045, 0.9)
e.set_xticks([0.01, 0.1, 0.5], ["0.01", "0.1", "0.5"])
e.minorticks_off()
e.set_xlabel("Topic 0 loading")
e.set_ylim(-0.6, len(m) - 0.4)
F.rec("D", al.groupby("celltype").topic_0.describe(percentiles=[0.1, 0.25, 0.75, 0.9]).reset_index())
# E mean and fraction
sp = (
    fb.groupby(["sample_title", "patient_id", "group"])
    .agg(
        M=("topic_0", "mean"),
        W=("h", "mean"),
        n=("h", "size"),
        low=("topic_0", lambda z: z[z <= CUT].mean()),
        high=("topic_0", lambda z: z[z > CUT].mean()),
    )
    .reset_index()
)
pe = (
    fb.groupby(["patient_id", "group"])
    .agg(M=("topic_0", "mean"), W=("h", "mean"), n=("h", "size"))
    .reset_index()
)
assert len(sp) == 25 and len(pe) == 20 and sp.high.notna().sum() == 16
sz = lambda n: 5 + n / 48
y4 = 5.46
h4 = 1.44
a = F.ax(0.5, y4, 1.32, h4, "Mean and fraction", "E", lx=0.02)
a.scatter(sp.M, sp.W, s=sz(sp.n), color=sp.group.map(GC), alpha=0.8, ec="white", lw=0.5, zorder=3)
a.scatter(pe.M, pe.W, marker="+", s=17, color="black", lw=0.7, zorder=4)
a.set_xlim(-0.02, 0.5)
a.set_ylim(-0.04, 0.92)
a.set_xticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
a.set_yticks([0, 0.4, 0.8], ["0", "0.4", "0.8"])
a.set_xlabel("Fibroblast mean M")
a.set_ylabel("Above-cut fraction W")
a.legend(
    handles=[
        plt.Line2D([], [], marker="o", ls="", ms=4.4, color="#8A95A5", mew=0, label="Specimen"),
        plt.Line2D([], [], marker="+", ls="", ms=4.5, color="black", mew=0.7, label="Person"),
    ],
    loc="upper left",
    bbox_to_anchor=(-0.02, 1.02),
)
F.rec("E", sp)
# F bins
b = F.ax(2.3, y4, 1.22, h4, "Bin means", "F", lx=1.94)
for col, mk in (("high", "o"), ("low", "s")):
    q = sp[sp[col].notna()]
    b.scatter(q.W, q[col], s=sz(q.n), marker=mk, color=q.group.map(GC), alpha=0.8, ec="white", lw=0.5)
for w, l in ((fb.topic_0[fb.h].mean(), "Above cut, 16"), (fb.topic_0[~fb.h].mean(), "Below cut, 25")):
    b.axhline(w, color="black", lw=0.6, ls=(0, (2, 2)))
    b.text(-0.02 if w > 0.3 else 0.17, w + (0.012 if w > 0.3 else 0.1), l, ha="left", va="bottom")
b.set_xlabel("Above-cut fraction W")
b.set_ylabel("Mean loading in the bin")
b.set_xlim(-0.04, 0.92)
b.set_ylim(0, 0.68)
b.set_xticks([0, 0.4, 0.8], ["0", "0.4", "0.8"])
b.set_yticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
# G variance shares across cuts
w = pd.read_csv(RES / "variance_share_by_cut.csv")
e7 = pd.read_csv(RES / "variance_shares.csv").set_index("population")
q = w[w.unit.eq("people")].sort_values("cut")
z = w[w.unit.eq("specimens")].sort_values("cut")
g = F.ax(4.0, y4, 1.16, h4, "Variance of M", "G", lx=3.62)
g.fill_between(q.cut, 0, 100 * q.prevalence, color="#4E86BC", lw=0)
g.fill_between(q.cut, 100 * q.prevalence, 100 * (1 - q.within), color="#C6D8E8", lw=0)
g.fill_between(q.cut, 100 * (1 - q.within), 100, color="#E9A764", lw=0)
g.plot(z.cut, 100 * z.prevalence, color="black", lw=0.9, ls=(0, (3, 1.4)))
g.axvline(CUT, color="black", lw=0.6, ls=(0, (2, 2)))
g.set_xlim(q.cut.min(), q.cut.max())
g.set_ylim(0, 100)
g.set_yticks([0, 50, 100])
g.set_xticks([0.1, 0.3, 0.5], ["0.1", "0.3", "0.5"])
g.set_xlabel("Cut")
g.set_ylabel("Share (%)", labelpad=1)
g.text(0.2, 34, "Prevalence", color="white")
g.text(0.38, 71, "Shared")
g.text(0.468, 88, "Bins")
print(
    "share at cut, people",
    e7.loc["people_20", ["prevalence", "within_bin", "twice_covariance"]].round(3).tolist(),
)
F.rec(
    "G",
    pd.concat(
        [
            w,
            e7.reset_index()
            .rename(columns=dict(population="unit", within_bin="within"))[["unit", "prevalence", "within"]]
            .assign(cut=CUT),
        ]
    ),
)
# H continuous constructions
D = pd.read_csv(RES / "continuous_draws.csv")
p1 = pd.read_csv(RES / "continuous_scores.csv").set_index("setting")
SH = pd.read_csv(RES / "check1_shapes.csv")
ob = sp.M.corr(sp.W, "spearman")
for nm_, cl_ in (("own skew", "skew-normal, fitted"), ("own skew 2", "Johnson SU, fitted")):
    sk = SH[cl_]
    D[nm_] = sk
    p1.loc[nm_] = [sk.median(), sk.quantile(0.025), sk.quantile(0.975), (sk >= ob - 1e-12).mean()]
h = F.ax(5.86, y4, 0.74, h4, "Continuous draws", "H", lx=5.24)
L = [
    "SD 0.5",
    "SD 0.75",
    "SD 1.0",
    "SD 1.25",
    "SD 1.5",
    "Own SD",
    "Own SD, centre",
    "Own skew 1",
    "Own skew 2",
]
for i, k in enumerate(D.columns):
    q = D[k].to_numpy()
    bw = h.violinplot([q], [i], widths=0.92, vert=False, showextrema=False, points=150)["bodies"][0]
    bw.set(facecolor="#A9C4DE" if i < 5 else "#4E86BC", alpha=1, edgecolor="none")
    h.scatter(np.median(q), i, s=6, color="black", zorder=4, lw=0)
    h.text(
        1.02,
        i,
        f"{100 * p1.share_reaching_observed[k]:.0f}%"
        if p1.share_reaching_observed[k] > 0.03 or i == 0
        else "2.5%",
        va="center",
        ha="left",
        fontsize=6.4,
        transform=h.get_yaxis_transform(),
    )
h.axvline(ob, color=CELL, lw=1)
h.set_yticks(range(9), L, fontsize=6.2)
h.set_ylim(8.6, -0.6)
h.set_xlim(0.8, 1)
h.set_xticks([0.8, 0.9, 1], ["0.8", "0.9", "1"])
h.set_xlabel("Correlation of M and W", x=0.4)
h.tick_params(axis="y", length=0)
F.rec("H", p1.reset_index())
F.save()
