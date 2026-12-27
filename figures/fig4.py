from style import *

F = Fig(4, 7.75)
a4 = pd.read_csv(RES / "attribution_genes.csv", index_col=0)
E = RES
x = pd.read_csv(E / "mean_inputs.csv", index_col=0).reindex(a4.index)
up = x.mean_input_fibroblast_high > x.baseline_low_fibroblasts
UP, DN, SH = "#D9803A", "#4E93BF", "#23303F"
NAMES = ["TIMP1", "CHI3L1", "FN1", "LUM", "DCN", "COL3A1"]
# A leading genes, two methods
t = a4.sort_values("ig_low", ascending=False).head(20)
a = F.ax(0.78, 0.3, 1.72, 2.62, "Leading genes", "A", lx=0.02)
y = np.arange(20)
a.barh(y, t.ig_low, 0.74, color=np.where(up[t.index], UP, DN), lw=0)
a.scatter(t.shapley_low, y, s=11, color=SH, lw=0, zorder=3)
a.set_yticks(y, [g + ("*" if t.decoder_rank[g] <= 50 else "") for g in t.index])
a.set_ylim(19.6, -0.6)
a.tick_params(axis="y", length=0)
a.set_xlabel("Attribution, below-cut reference")
a.legend(
    handles=[
        Rectangle((0, 0), 1, 1, fc=UP, label="Higher input"),
        Rectangle((0, 0), 1, 1, fc=DN, label="Lower input"),
        plt.Line2D([], [], marker="o", ls="", ms=3.4, color=SH, mew=0, label="Shapley"),
    ],
    loc="lower right",
    handlelength=0.8,
    handleheight=0.8,
)
F.rec("A", t.reset_index(names="gene"))
# B naming genes under both references
b = F.ax(3.3, 0.3, 1.38, 1.05, "Naming genes", "B", lx=2.72)
rl = x.mean_input_fibroblast_high / x.baseline_low_fibroblasts
ra = x.mean_input_fibroblast_high / x.baseline_all_cells
for i, g in enumerate(NAMES):
    b.plot([a4.ig_low[g], a4.ig_all[g]], [i, i], color="#D3D7DE", lw=2, zorder=0)
    b.scatter(a4.ig_low[g], i, s=22, color=CHECK, lw=0, zorder=3)
    b.scatter(a4.ig_all[g], i, s=22, marker="D", color="#58B3A4", lw=0, zorder=3)
b.axvline(0, color="black", lw=0.6)
b.set_yticks(range(6), NAMES)
b.set_ylim(5.6, -0.6)
b.tick_params(axis="y", length=0)
b.set_xlabel("Attribution")
b.set_xlim(-0.013, 0.055)
b.set_xticks([0, 0.025, 0.05], ["0", "0.025", "0.05"])
LB = 1
for j, (k, h) in enumerate(
    (("ig_low_rank", "Rank"), ("lo", "Input\nratio"), ("ig_all_rank", "Rank"), ("al", "Input\nratio"))
):
    xx = 1.13 + j * 0.33 + (0.06 if j > 1 else 0)
    b.text(xx, -0.8, h, transform=b.get_yaxis_transform(), ha="center", fontsize=6.6, linespacing=0.95)
    for i, g in enumerate(NAMES):
        b.text(
            xx,
            i,
            f"{a4[k][g]:,}" if "rank" in k else f"{(rl if k == 'lo' else ra)[g]:.1f}",
            transform=b.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=6.6,
        )
b.text(1.2, -1.95, "Below-cut", transform=b.get_yaxis_transform(), ha="center", fontsize=6.6)
b.text(1.9, -1.95, "All-cell", transform=b.get_yaxis_transform(), ha="center", fontsize=6.6)
b.scatter([1.015], [-2.15], s=14, color=CHECK, lw=0, transform=b.get_yaxis_transform(), clip_on=False)
b.scatter(
    [1.755],
    [-2.15],
    s=14,
    marker="D",
    color="#58B3A4",
    lw=0,
    transform=b.get_yaxis_transform(),
    clip_on=False,
)
F.rec(
    "B",
    pd.DataFrame(
        dict(
            gene=NAMES,
            ig_low=a4.ig_low[NAMES],
            rank_low=a4.ig_low_rank[NAMES],
            input_ratio_low=rl[NAMES],
            ig_all=a4.ig_all[NAMES],
            rank_all=a4.ig_all_rank[NAMES],
            input_ratio_all=ra[NAMES],
        )
    ),
)
# C perturbation
p = pd.read_csv(RES / "perturbation.csv").query("renormalised")
o = [
    "TIMP1+CHI3L1+MMP1+MMP3",
    "TIMP1+CHI3L1",
    "TIMP1",
    "CHI3L1",
    "FN1",
    "LUM",
    "DCN",
    "COL3A1",
    "COL3A1+DCN+LUM",
]
c = F.ax(3.92, 1.92, 1.55, 1.0, "Direct perturbation", "C", lx=2.72)
hh = 0.37
for i, g in enumerate(o):
    for k, (how, cc) in enumerate((("reference", CHECK), ("zero", "#9CC3E3"))):
        r = p[p.genes.eq(g) & p.set_to.eq(how)].iloc[0]
        c.barh(i + (k - 0.5) * hh, r.change, hh, color=cc, lw=0)
    c.text(
        1.03,
        i,
        f"{100 * p[p.genes.eq(g) & p.set_to.eq('reference')].still_above.iloc[0]:.0f}%",
        transform=c.get_yaxis_transform(),
        va="center",
        fontsize=6.6,
    )
c.axvline(0, color="black", lw=0.6)
c.set_yticks(
    range(len(o)), ["All four leaders", "TIMP1, CHI3L1"] + o[2:8] + ["COL3A1, DCN, LUM"], fontsize=6.5
)
c.set_ylim(len(o) - 0.4, -0.6)
c.tick_params(axis="y", length=0)
c.set_xlabel("Change in mean loading (from 0.50)")
c.text(1.03, -1.0, "Still above", transform=c.get_yaxis_transform(), fontsize=6.6)
c.legend(
    handles=[
        Rectangle((0, 0), 1, 1, fc=k, label=l) for k, l in ((CHECK, "To reference"), ("#9CC3E3", "To zero"))
    ],
    loc="upper left",
    bbox_to_anchor=(1.27, 0.95),
    handlelength=0.8,
    handleheight=0.8,
)
F.rec("C", p)
# D all genes
d = F.ax(0.6, 3.5, 2.12, 1.95, "Decoder and encoder", "D", lx=0.02)
lk = {"symlog": lambda v: np.sign(v) * np.log10(1 + np.abs(v) / 1e-5)}["symlog"]
cc = np.where(up, UP, DN)
d.scatter(a4.decoder_rank, lk(a4.ig_low), s=2.4, color=cc, alpha=0.4, lw=0, rasterized=True)
off = {
    "TIMP1": (7, 1),
    "CHI3L1": (-4, 9),
    "FN1": (-20, -3),
    "LUM": (5, 6),
    "DCN": (6, -6),
    "COL3A1": (-3, 8),
    "MMP1": (3, -8),
    "CFD": (-3, 6),
    "APOD": (-22, -6),
    "COL1A1": (6, 1),
}
for g, (dx, dy) in off.items():
    d.scatter(
        a4.decoder_rank[g],
        lk(a4.ig_low[g]),
        s=17,
        color=cc[a4.index.get_loc(g)],
        ec="black",
        lw=0.6,
        zorder=4,
    )
    d.annotate(
        g,
        (a4.decoder_rank[g], lk(a4.ig_low[g])),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=6.8,
        va="center",
    )
d.axhline(0, color="black", lw=0.5)
d.set_xscale("log")
d.set_xlim(0.8, 9000)
d.set_xticks([1, 10, 100, 1000, 7000], ["1", "10", "100", "1,000", "7,000"])
d.minorticks_off()
v = [-1e-2, -1e-3, -1e-4, 0, 1e-4, 1e-3, 1e-2]
d.set_yticks([lk(z) for z in v], ["−0.01", "−0.001", "−0.0001", "0", "0.0001", "0.001", "0.01"])
d.set_xlabel("Decoder rank")
d.set_ylabel("Attribution, below-cut reference", labelpad=1)
F.rec("D", a4[["ig_low", "ig_low_rank", "decoder_rank"]].assign(input_ratio=rl).reset_index(names="gene"))
# E melanocytes
m = pd.read_csv(RES / "melanocyte_attribution.csv", index_col=0)
e = F.ax(3.38, 3.5, 1.1, 1.95, "Melanocyte loading", "E", lx=2.86)
yy = np.arange(len(m))
f7 = m.input_above_reference.astype(bool)
e.barh(yy, m.mean_attribution, 0.74, color=np.where(f7, LIN["melanocyte"], "#CDB6D8"), lw=0)
e.set_yticks(yy, [g + ("*" if q else "") for g, q in zip(m.index, m.in_decoder_top50)])
e.set_ylim(len(m) - 0.4, -0.6)
e.tick_params(axis="y", length=0)
e.set_xlabel("Attribution, all-cell reference")
e.legend(
    handles=[
        Rectangle((0, 0), 1, 1, fc=k, label=l)
        for k, l in ((LIN["melanocyte"], "Higher input"), ("#CDB6D8", "Lower input"))
    ][: 2 if (~f7).any() else 1],
    loc="lower right",
    handlelength=0.8,
    handleheight=0.8,
)
F.rec("E", m.reset_index(names="gene"))
# F gene sets
g = pd.read_csv(RES / "gene_sets.csv")
S = [
    ("INFLAMMATORY_RESPONSE", "Inflammatory\nresponse"),
    ("TNFA_SIGNALING_VIA_NFKB", "TNFα/NF-κB"),
    ("EPITHELIAL_MESENCHYMAL_TRANSITION", "Matrix\n(EMT)"),
]
h = F.ax(5.28, 3.5, 1.52, 1.95, "Hallmark sets", "F", lx=4.62)
mk = {
    "high_raised": "o",
    "shapley_raised": "s",
    "high_raised_allcell_ref": "D",
    "high_all": "^",
    "ulcer_minus_intact": "v",
}
yt = []
y0 = 0
for s, l in S:
    for w in ("", " (without TIMP1, CHI3L1)"):
        q = g[g.gene_set.eq(s + w)].set_index("profile")
        if not len(q):
            continue
        r = q.loc["high_raised"]
        h.barh(y0, 100 * r.matched_p95, 0.78, color="#E3E6EB", lw=0)
        h.plot([100 * r.matched_median] * 2, [y0 - 0.39, y0 + 0.39], color="#7D8794", lw=1)
        col = UP if r.p < 0.05 else "#8C96A3"
        for k in mk:
            h.scatter(
                100 * q.share[k],
                y0 + (0 if k == "high_raised" else 0.0),
                s=30 if k == "high_raised" else 9,
                marker=mk[k],
                color=col if k == "high_raised" else "white",
                ec=col if k == "high_raised" else "black",
                lw=0 if k == "high_raised" else 0.55,
                zorder=4 if k == "high_raised" else 3,
            )
        h.text(1.0, y0, f"{r.p:.3f}", transform=h.get_yaxis_transform(), ha="right", va="center")
        yt.append((y0, l if not w else "without\nTIMP1"))
        y0 += 1
    y0 += 0.5
h.set_yticks(*zip(*yt))
h.tick_params(axis="y", length=0)
h.set_ylim(y0 - 0.9, -0.7)
h.set_xlim(0, 58)
h.set_xticks([0, 20, 40])
h.set_xlabel("Share of positive attribution (%)")
h.text(1.0, -0.85, "p", transform=h.get_yaxis_transform(), ha="right")
F.rec("F", g)
# G, H independent arrays
v = pd.read_csv(RES / "array_scores.csv")
ct = pd.read_csv(RES / "array_contrasts.csv").query("contrast=='6 ulcers v 6 intact'").set_index("score")
ULC = "#C0503F"
gc = {"DFU": ULC, "DM": GC["DM"], "NDM": GC["H"]}
s_ = F.ax(0.5, 6.08, 2.0, 1.22, "Independent ulcers", "G", lx=0.02)
for i, (k, l) in enumerate(
    (("attribution 50", "Attribution"), ("decoder 50", "Decoder"), ("three naming genes", "Naming genes"))
):
    q = v[v.score.eq(k)]
    for j, (gs, dx) in enumerate(((["DFU"], -0.2), (["DM", "NDM"], 0.2))):
        w = q[q.group.isin(gs)]
        s_.scatter(i + dx + swarm(w.value, 0.13, 0.08), w.value, s=15, color=w.group.map(gc), lw=0, zorder=3)
        s_.plot([i + dx - 0.15, i + dx + 0.15], [w.value.mean()] * 2, color="black", lw=1.2, zorder=2)
    s_.text(
        i,
        2.12,
        f"AUC {ct.auc[k]:.2f}\np = {ct.p_rank[k]:.3f}"
        if ct.p_rank[k] < 0.1
        else f"AUC {ct.auc[k]:.2f}\np = {ct.p_rank[k]:.2f}",
        ha="center",
        va="top",
        fontsize=6.6,
        linespacing=1.05,
    )
s_.axhline(0, color="black", lw=0.5, ls=(0, (2, 2)), zorder=0)
s_.set_xticks(range(3), ["Attribution,\n50 genes", "Decoder,\n50 genes", "COL3A1,\nDCN, LUM"])
s_.set_ylim(-1.35, 2.1)
s_.set_yticks([-1, 0, 1])
s_.set_xlim(-0.45, 2.45)
s_.set_ylabel("Mean gene z-score")
F.rec("G", v[v.score.isin(["attribution 50", "decoder 50", "three naming genes"])])
Z = pd.read_csv(RES / "array_heatmap.csv", index_col=0)
o = (
    [c_ for c_ in Z.columns if c_.startswith("DFU")]
    + [c_ for c_ in Z.columns if c_.startswith("DM")]
    + [c_ for c_ in Z.columns if c_.startswith("NDM")]
)
Z = Z[o]
diff = Z.iloc[:, :6].mean(1) - Z.iloc[:, 6:].mean(1)
Z = Z.loc[diff.sort_values(ascending=False).index]
hm = F.ax(3.0, 6.08, 3.8, 1.1, "Fifty attributed genes", "H", lx=2.7)
im = hm.imshow(
    Z.T,
    aspect="auto",
    cmap=mpl.colors.LinearSegmentedColormap.from_list(
        "d", ["#2E6FA8", "#A9CBE6", "white", "#F0A98F", "#B23A2E"]
    ),
    vmin=-2,
    vmax=2,
)
hm.set_xticks(range(50), Z.index, rotation=90, fontsize=5.2)
hm.set_yticks([])
hm.tick_params(length=0, pad=1.5)
[hm.spines[q].set_visible(False) for q in hm.spines]
for (a0, a1), k in (((-0.5, 5.5), "DFU"), ((5.5, 8.5), "DM"), ((8.5, 11.5), "NDM")):
    hm.add_patch(Rectangle((-1.45, a0 + 0.06), 0.7, a1 - a0 - 0.12, fc=gc[k], lw=0, clip_on=False))
hm.set_xlim(-0.5, 49.5)
hm.axhline(5.5, color="black", lw=0.7)
hm.axvline((diff > 0).sum() - 0.5, color="black", lw=0.7)
from matplotlib.lines import Line2D

hm.legend(
    handles=[
        Rectangle((0, 0), 1, 1, fc=gc[k], label=l)
        for k, l in (("DFU", "Ulcer"), ("DM", "Intact, diabetic"), ("NDM", "Intact, non-diabetic"))
    ],
    ncol=3,
    loc="lower right",
    bbox_to_anchor=(0.86, 1.0),
    handlelength=0.8,
    handleheight=0.8,
    columnspacing=0.8,
)
cb = F.ax(6.42, 5.97, 0.38, 0.055)
F.f.colorbar(im, cax=cb, orientation="horizontal", ticks=[-2, 2])
cb.tick_params(length=1.5, labelsize=6)
cb.xaxis.set_ticks_position("top")
F.rec("H", Z.reset_index(names="gene"))
F.save()
