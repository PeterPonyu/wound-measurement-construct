"""Figure 4: the genes behind the score, and their behaviour in independent ulcers."""

from style import *

F = Fig(4, 7.0)
a4 = pd.read_csv(RES / "attribution_genes.csv", index_col=0)
E = RES
x = pd.read_csv(E / "mean_inputs.csv", index_col=0).reindex(a4.index)
up = x.mean_input_fibroblast_high > x.baseline_low_fibroblasts
UP, DN, SH = "#D9803A", "#4E93BF", "#23303F"
NAMES = ["TIMP1", "CHI3L1", "FN1", "LUM", "DCN", "COL3A1"]
RH, AH = CHECK, "#58B3A4"
# A leading genes, two methods
t = a4.sort_values("ig_low", ascending=False).head(20)
a = F.ax(0.78, 0.3, 1.5, 2.36, "Leading genes", "A", lx=0.02)
y = np.arange(20)
a.barh(y, t.ig_low, 0.74, color=np.where(up[t.index], UP, DN), lw=0)
a.scatter(t.shapley_low, y, s=11, color=SH, lw=0, zorder=3)
a.set_yticks(y, t.index)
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
# B the six naming genes: attribution under two references, and direct perturbation, in shared rows
rl = x.mean_input_fibroblast_high / x.baseline_low_fibroblasts
ra = x.mean_input_fibroblast_high / x.baseline_all_cells
Y = 0.68
H = 1.98
R9 = 9
b = F.ax(3.22, Y, 0.98, H * 6 / R9)
F.f.text(3.22 / W, 1 - 0.245 / F.h, "Naming genes", fontsize=7.8, va="bottom")
F.f.text(2.62 / W, 1 - 0.245 / F.h, "B", fontsize=9.5, va="bottom")
for i, g in enumerate(NAMES):
    b.plot([a4.ig_low[g], a4.ig_all[g]], [i, i], color="#D3D7DE", lw=2, zorder=0)
    b.scatter(a4.ig_low[g], i, s=22, color=RH, lw=0, zorder=3)
    b.scatter(a4.ig_all[g], i, s=22, marker="D", color=AH, lw=0, zorder=3)
b.axvline(0, color="black", lw=0.6)
b.set_yticks(range(6), NAMES)
b.set_ylim(5.5, -0.5)
b.tick_params(axis="y", length=0)
b.set_xlabel("Attribution")
b.set_xlim(-0.013, 0.055)
b.set_xticks([0, 0.025, 0.05], ["0", "0.025", "0.05"])
tr = b.get_yaxis_transform()
cols = (
    (1.13, "ig_low_rank", "Rank"),
    (1.43, "lo", "Input\nratio"),
    (1.80, "ig_all_rank", "Rank"),
    (2.10, "al", "Input\nratio"),
)
for xx, k, h in cols:
    b.text(xx, -0.75, h, transform=tr, ha="center", va="bottom", fontsize=6.4, linespacing=0.95)
    for i, g in enumerate(NAMES):
        b.text(
            xx,
            i,
            f"{a4[k][g]:,}" if "rank" in k else f"{(rl if k == 'lo' else ra)[g]:.1f}",
            transform=tr,
            ha="center",
            va="center",
            fontsize=6.4,
        )
for xx, l, mk, cc in ((1.07, "Below-cut", "o", RH), (1.74, "All-cell", "D", AH)):
    b.scatter([xx], [-2.05], s=14, marker=mk, color=cc, lw=0, transform=tr, clip_on=False)
    b.text(xx + 0.06, -2.02, l, transform=tr, ha="left", va="center", fontsize=6.4)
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
p = pd.read_csv(RES / "perturbation.csv").query("renormalised")
o = NAMES + ["COL3A1+DCN+LUM", "TIMP1+CHI3L1", "TIMP1+CHI3L1+MMP1+MMP3"]
c = F.ax(5.5, Y, 1.3, H)
hh = 0.36
for i, g in enumerate(o):
    for k, (how, cc) in enumerate((("reference", "#8E4B9E"), ("zero", "#D3B3DC"))):
        r = p[p.genes.eq(g) & p.set_to.eq(how)].iloc[0]
        c.barh(i + (k - 0.5) * hh, r.change, hh, color=cc, lw=0)
    if i > 5:
        c.text(
            -0.03,
            i,
            {6: "COL3A1, DCN and LUM", 7: "TIMP1 and CHI3L1", 8: "TIMP1, CHI3L1, MMP1 and MMP3"}[i],
            transform=c.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=6.8,
        )
c.axvline(0, color="black", lw=0.6)
c.set_yticks([])
c.set_ylim(8.5, -0.5)
c.set_xlabel("Change in loading (from 0.50)")
c.set_xlim(-0.125, 0.045)
c.set_xticks([-0.1, -0.05, 0], ["−0.1", "−0.05", "0"])
c.legend(
    handles=[
        Rectangle((0, 0), 1, 1, fc=k, label=l)
        for k, l in (("#8E4B9E", "Set to reference"), ("#D3B3DC", "Set to zero"))
    ],
    loc="lower left",
    bbox_to_anchor=(-0.02, 1.0),
    handlelength=0.8,
    handleheight=0.8,
)
F.rec("B perturbation", p)
# C all genes
d = F.ax(0.6, 3.2, 1.98, 1.76, "All panel genes", "C", lx=0.02)
lk = lambda v: np.sign(v) * np.log10(1 + np.abs(v) / 1e-5)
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
F.rec("C", a4[["ig_low", "ig_low_rank", "decoder_rank"]].assign(input_ratio=rl).reset_index(names="gene"))
# D melanocytes
m = pd.read_csv(RES / "melanocyte_attribution.csv", index_col=0)
e = F.ax(3.28, 3.2, 0.98, 1.76, "Melanocytes", "D", lx=2.76)
yy = np.arange(len(m))
f7 = m.input_above_reference.astype(bool)
e.barh(yy, m.mean_attribution, 0.74, color=np.where(f7, UP, DN), lw=0)
e.set_yticks(yy, m.index, fontsize=6.6)
e.set_ylim(len(m) - 0.4, -0.6)
e.tick_params(axis="y", length=0)
e.set_xlabel("Attribution,\nall-cell reference")
F.rec("D", m.reset_index(names="gene"))
# E gene sets: three Hallmark sets and four published fibroblast states against matched sets
g = pd.read_csv(RES / "gene_sets.csv")
Z = pd.read_csv(RES / "fibroblast_states.csv")
S = [
    ("INFLAMMATORY_RESPONSE", "Inflammatory"),
    ("TNFA_SIGNALING_VIA_NFKB", "TNFα/NF-κB"),
    ("EPITHELIAL_MESENCHYMAL_TRANSITION", "EMT"),
]
h = F.ax(5.32, 3.2, 1.48, 1.76, "Gene sets", "E", lx=4.46)
mk = {"shapley_raised": "s", "high_raised_allcell_ref": "D", "high_all": "^", "ulcer_minus_intact": "v"}
yt = []
y0 = 0


def row(y0, share, med, p95, p_, others=()):
    h.barh(y0, 100 * p95, 0.8, color="#E3E6EB", lw=0)
    h.plot([100 * med] * 2, [y0 - 0.4, y0 + 0.4], color="#7D8794", lw=1)
    col = UP if p_ < 0.05 else "#7D8794"
    for k, z in others:
        h.scatter(100 * z, y0, s=8, marker=mk[k], color="white", ec="black", lw=0.5, zorder=3)
    h.scatter(100 * share, y0, s=26, color=col, lw=0, zorder=4)
    h.text(1.0, y0, f"{p_:.3f}", transform=h.get_yaxis_transform(), ha="right", va="center", fontsize=6.6)


for s, l in S:
    for w_ in ("", " (without TIMP1, CHI3L1)"):
        q = g[g.gene_set.eq(s + w_)].set_index("profile")
        if not len(q):
            continue
        r = q.loc["high_raised"]
        row(y0, r.share, r.matched_median, r.matched_p95, r.p, [(k, q.share[k]) for k in mk])
        yt.append((y0, l if not w_ else "without TIMP1"))
        y0 += 1
y0 += 0.45
for k, l in (
    ("FB-I", "FB-I, POSTN"),
    ("FB-II", "FB-II, CCL19"),
    ("FB-III", "FB-III, LEPR"),
    ("FB-prolif", "Proliferating"),
):
    q = Z[Z.state.eq(k)].set_index("reference")
    r = q.loc["ig_low"]
    row(y0, r.share, r.matched_median, r.matched_p95, r.p, [("high_raised_allcell_ref", q.share["ig_all"])])
    yt.append((y0, l))
    y0 += 1
h.set_yticks(*zip(*yt), fontsize=6.6)
h.tick_params(axis="y", length=0)
h.set_ylim(y0 - 0.4, -0.6)
h.set_xlim(0, 60)
h.set_xticks([0, 20, 40])
h.set_xlabel("Positive attribution (%)")
h.text(1.0, -0.72, "p", transform=h.get_yaxis_transform(), ha="right", va="bottom")
F.rec("E", pd.concat([g, Z.rename(columns=dict(state="gene_set", reference="profile"))]))
# F, G independent arrays
v = pd.read_csv(RES / "array_scores.csv")
ct = pd.read_csv(RES / "array_contrasts.csv").query("contrast=='6 ulcers v 6 intact'").set_index("score")
ULC = "#C0503F"
gc = {"DFU": ULC, "DM": GC["DM"], "NDM": GC["H"]}
y5 = 5.62
s_ = F.ax(0.5, y5, 1.86, 0.98, "Independent ulcers", "F", lx=0.02)
for i, k in enumerate(("attribution 50", "decoder 50", "three naming genes")):
    q = v[v.score.eq(k)]
    for j, (gs, dx) in enumerate(((["DFU"], -0.2), (["DM", "NDM"], 0.2))):
        w = q[q.group.isin(gs)]
        s_.scatter(i + dx + swarm(w.value, 0.13, 0.08), w.value, s=15, color=w.group.map(gc), lw=0, zorder=3)
        s_.plot([i + dx - 0.15, i + dx + 0.15], [w.value.mean()] * 2, color="black", lw=1.2, zorder=2)
    s_.text(i, 1.62, f"AUC {ct.auc[k]:.2f}", ha="center", va="top", fontsize=6.6)
s_.axhline(0, color="black", lw=0.5, ls=(0, (2, 2)), zorder=0)
s_.set_xticks(range(3), ["Attribution,\n50 genes", "Decoder,\n50 genes", "COL3A1,\nDCN, LUM"])
s_.set_ylim(-1.4, 1.62)
s_.set_yticks([-1, 0, 1])
s_.set_xlim(-0.45, 2.45)
s_.set_ylabel("Mean gene z-score")
F.rec("F", v[v.score.isin(["attribution 50", "decoder 50", "three naming genes"])])
Z = pd.read_csv(RES / "array_heatmap.csv", index_col=0)
o = (
    [c_ for c_ in Z.columns if c_.startswith("DFU")]
    + [c_ for c_ in Z.columns if c_.startswith("DM")]
    + [c_ for c_ in Z.columns if c_.startswith("NDM")]
)
Z = Z[o]
diff = Z.iloc[:, :6].mean(1) - Z.iloc[:, 6:].mean(1)
Z = Z.loc[diff.sort_values(ascending=False).index]
hm = F.ax(2.92, y5, 3.88, 0.98, "Fifty attributed genes", "G", lx=2.56)
im = hm.imshow(
    Z.T,
    aspect="auto",
    cmap=mpl.colors.LinearSegmentedColormap.from_list(
        "d", ["#2E6FA8", "#A9CBE6", "white", "#F0A98F", "#B23A2E"]
    ),
    vmin=-2,
    vmax=2,
)
hm.set_xticks(range(50), Z.index, rotation=90, fontsize=5.4)
hm.set_yticks([])
hm.tick_params(length=0, pad=1.5)
[hm.spines[q].set_visible(False) for q in hm.spines]
for (a0, a1), k in (((-0.5, 5.5), "DFU"), ((5.5, 8.5), "DM"), ((8.5, 11.5), "NDM")):
    hm.add_patch(Rectangle((-1.45, a0 + 0.06), 0.7, a1 - a0 - 0.12, fc=gc[k], lw=0, clip_on=False))
hm.set_xlim(-0.5, 49.5)
hm.axhline(5.5, color="black", lw=0.7)
hm.axvline((diff > 0).sum() - 0.5, color="black", lw=0.7)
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
cb = F.ax(6.42, y5 - 0.11, 0.38, 0.055)
F.f.colorbar(im, cax=cb, orientation="horizontal", ticks=[-2, 2])
cb.tick_params(length=1.5, labelsize=6)
cb.xaxis.set_ticks_position("top")
F.rec("G", Z.reset_index(names="gene"))
F.save()
