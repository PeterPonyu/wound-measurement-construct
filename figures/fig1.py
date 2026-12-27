from style import *

F = Fig(1, 8.62)
f = F.f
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
# ---- B: composition of all 33 foot specimens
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
b = F.ax(0.5, 2.9, 5.35, 1.08, None, "B", lx=0.02)
b.set_title("Specimen composition", loc="left", x=0, pad=8)
base = np.zeros(len(t))
for l in LIN:
    b.bar(pos, t[l], 0.86, bottom=base, color=LIN[l], lw=0, label=LN[l])
    base += t[l].to_numpy()
b.set_xticks(pos, t.sample_title, rotation=90, fontsize=6.4)
b.tick_params(axis="x", length=0)
b.set_ylim(0, 1)
b.set_xlim(-0.8, pos[-1] + 0.8)
b.set_yticks([0, 0.5, 1])
b.set_ylabel("Share of cells")
b.spines["bottom"].set_visible(False)
for gg in GC:
    q = [pos[i] for i in np.flatnonzero(t.g.eq(gg))]
    b.add_patch(
        Rectangle(
            (q[0] - 0.43, -0.31), q[-1] - q[0] + 0.86, 0.035, transform=b.transData, fc=GC[gg], clip_on=False
        )
    )
    b.text(
        np.mean([q[0], q[-1]]),
        -0.335,
        {"DFU-H": "Healed", "DFU-NH": "Non-healed", "DM": "Intact, diabetic", "H": "Intact, non-diabetic"}[
            gg
        ],
        ha="center",
        va="top",
        fontsize=6.8,
    )
for p, q in t.groupby("p"):
    if len(q) > 1:
        u = [pos[i] for i in q.index]
        b.plot([u[0] - 0.3, u[-1] + 0.3], [1.035] * 2, color="black", lw=0.9, clip_on=False)
hd, lb = b.get_legend_handles_labels()
b.legend(
    hd,
    lb,
    loc="center left",
    bbox_to_anchor=(1.01, 0.5),
    handlelength=0.8,
    handleheight=0.8,
    labelspacing=0.22,
    fontsize=6.6,
)
F.rec("B", t.drop(columns=["o", "pm"]))
# ---- C, D: embeddings
import matplotlib.patheffects as pe_

u = pd.read_parquet(RES / "discovery_umap.parquet")
r = np.random.default_rng(1).permutation(len(u))
y3 = 4.68
halo = [pe_.withStroke(linewidth=1.8, foreground="white")]
c = F.ax(0.1, y3, 1.98, 1.78, "Lineages", "C", lx=0.02)
c.set_title("Lineages", loc="left", x=0.1)
c.scatter(u.x.iloc[r], u.y.iloc[r], s=0.4, c=u.celltype.iloc[r].map(LIN), lw=0, rasterized=True)
c.axis("off")
d = F.ax(2.12, y3, 1.98, 1.78, "Topic 0 loading", "D", lx=2.04)
d.set_title("Topic 0 loading", loc="left", x=0.1)
o = np.argsort(u.topic_0.to_numpy())
cm = mpl.colors.LinearSegmentedColormap.from_list(
    "t", ["#E4E6EA", "#F3C98B", "#DE6E4B", "#8E2A5B", "#3A1650"]
)
s = d.scatter(
    u.x.iloc[o], u.y.iloc[o], s=0.4, c=u.topic_0.iloc[o], cmap=cm, vmin=0, vmax=0.8, lw=0, rasterized=True
)
d.axis("off")
cb = F.ax(4.06, y3 + 0.06, 0.06, 0.5)
f.colorbar(s, cax=cb, ticks=[0, 0.4, 0.8])
cb.tick_params(length=1.5)
dy = {"melanocyte": 1.9, "lymphatic_ec": -2.0, "mast": -1.1, "sweat_gland": 1.2, "b_plasma": -1.6}
for l in LIN:
    q = u[u.celltype.eq(l)]
    h2, xe, ye = np.histogram2d(q.x, q.y, 40)
    i, j = np.unravel_index(h2.argmax(), h2.shape)
    c.text(xe[i], ye[j] + dy.get(l, 0), LN[l], ha="center", va="center", fontsize=6.4, path_effects=halo)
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
# ---- E: loading by lineage
al = cells()
al = al[al.role.eq("discovery_foot")]
m = al.groupby("celltype").topic_0.mean().sort_values()
e = F.ax(5.05, y3, 1.76, 1.52, "Loading by lineage", "E", lx=4.38)
for i, l in enumerate(m.index):
    v = al.topic_0[al.celltype.eq(l)]
    q = v.quantile([0.1, 0.25, 0.75, 0.9]).to_numpy()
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
F.rec("E", al.groupby("celltype").topic_0.describe(percentiles=[0.1, 0.25, 0.75, 0.9]).reset_index())
# ---- F: marker dots
k = pd.read_csv(RES / "marker_dots.csv")
G = [
    "TIMP1",
    "CHI3L1",
    "FN1",
    "DCN",
    "LUM",
    "COL1A1",
    "PDGFRA",
    "PMEL",
    "KRT14",
    "LYZ",
    "CD3D",
    "MS4A1",
    "PECAM1",
    "CCL21",
    "RGS5",
    "TPSAB1",
    "DCD",
]
G = [g for g in G if g in set(k.gene)]
k["celltype"] = k.celltype.replace(
    {"Fibro.": "Fibroblast", "Keratin.": "Keratinocyte", "Lymph EC": "Lymphatic EC", "Melano.": "Melanocyte"}
)
O = [
    "Fibroblast",
    "Melanocyte",
    "Mural",
    "Keratinocyte",
    "Blood EC",
    "Lymphatic EC",
    "Myeloid",
    "T cell",
    "B/plasma",
    "Mast",
    "Gland",
]
O = [q for q in O if q in set(k.celltype)]
assert len(O) == k.celltype.nunique(), sorted(k.celltype.unique())
k = k[k.gene.isin(G)]
y4 = 6.68
h = F.ax(0.82, y4, 3.1, 1.42, "Marker genes", "F", lx=0.02)
cm2 = mpl.colors.LinearSegmentedColormap.from_list("m", ["#E9EEF3", "#8DB9D8", "#2E7DB8", "#12365E"])
s = h.scatter(
    k.gene.map(G.index),
    k.celltype.map(O.index),
    s=np.where(k.detected_fraction < 0.01, 0, 2 + 58 * k.detected_fraction),
    c=k.scaled,
    cmap=cm2,
    vmin=0,
    vmax=1,
    lw=0.25,
    ec="#4A5560",
)
h.set_xticks(range(len(G)), G, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.6)
h.set_yticks(
    range(len(O)),
    [{"Blood EC": "Endothelial", "Lymphatic EC": "Lymphatic", "Gland": "Sweat gland"}.get(q, q) for q in O],
)
h.set_ylim(len(O) - 0.4, -0.6)
h.set_xlim(-0.6, len(G) - 0.4)
h.tick_params(length=0)
[h.spines[q].set_visible(False) for q in h.spines]
hl = [
    plt.Line2D(
        [],
        [],
        marker="o",
        ls="",
        ms=np.sqrt(2 + 58 * v),
        mfc="#8DB9D8",
        mec="#4A5560",
        mew=0.25,
        label=f"{v:.0%}",
    )
    for v in (0.1, 0.5, 1)
]
h.legend(
    handles=hl,
    loc="upper left",
    bbox_to_anchor=(1.0, 1.06),
    title="Detected",
    title_fontsize=6.6,
    labelspacing=0.45,
)
cb = F.ax(4.06, y4 + 0.92, 0.06, 0.42)
f.colorbar(s, cax=cb, ticks=[0, 1])
cb.set_title("Scaled", fontsize=6.6, pad=3)
cb.tick_params(length=1.5)
F.rec("F", k)
# ---- G: counts of fibroblasts by loading
j = F.ax(5.05, y4, 1.76, 1.42, "Fibroblast loadings", "G", lx=4.56)
fb = al[al.celltype.eq("fibroblast")]
bins = np.linspace(0, 1, 41)
rec = []
for gg in ("DFU-H", "DFU-NH", "H"):
    n, _ = np.histogram(fb.topic_0[fb.group.eq(gg)], bins)
    j.stairs(
        np.where(n > 0, n, np.nan),
        bins,
        color=GC[gg],
        lw=1.2,
        label={"DFU-H": "Healed", "DFU-NH": "Non-healed", "H": "Non-diabetic"}[gg],
    )
    rec.append(pd.DataFrame(dict(group=gg, bin_left=bins[:-1], cells=n)))
j.axvline(CUT, color="black", lw=0.6, ls=(0, (2, 2)))
j.set_yscale("log")
j.set_ylim(0.8, 2e4)
j.set_xlim(0, 1)
j.set_xlabel("Topic 0 loading")
j.set_ylabel("Fibroblasts per 0.025")
j.legend(loc="upper right")
F.rec("G", pd.concat(rec))
F.save()
