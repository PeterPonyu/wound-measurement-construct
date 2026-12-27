from style import *

F = Fig(6, 7.0)
pe = pd.read_csv(RES / "people_readouts.csv")
a2 = pd.read_csv(RES / "composition_people.csv")
hold = pd.read_csv(RES / "unseen_people_scores.csv")
T = pd.read_csv(RES / "specimens.csv")
g16 = T.p[T.sample_title.eq("G16")].iloc[0]


def bygroup(ax, frame, col, y="Mean loading M"):
    for i, g in enumerate(GC):
        v = frame[frame.group.eq(g)]
        ax.scatter(i + swarm(v[col], 0.3, 0.035), v[col], s=18, color=GC[g], lw=0)
        ax.plot([i - 0.36, i + 0.36], [v[col].median()] * 2, color="black", lw=1.2)
    ax.set_xticks(
        range(4), ["Healed\nulcer", "Non-h.\nulcer", "Diab.\nintact", "Non-d.\nintact"], fontsize=6.5
    )
    ax.set_ylabel(y)
    ax.set_ylim(0, None)
    ax.set_xlim(-0.5, 3.5)


# A frozen, B held out
a = F.ax(0.5, 0.3, 1.62, 1.5, "Frozen model", "A", lx=0.02)
bygroup(a, pe, "M")
gM = float(pe.M[pe.patient_id.eq(g16)].iloc[0])
a.annotate("G16", (3, gM), xytext=(2.4, gM), va="center", ha="right", arrowprops=dict(arrowstyle="-", lw=0.5))
F.rec("A", pe[["patient_id", "group", "n_fib", "M"]])
b = F.ax(2.62, 0.3, 1.62, 1.5, "Unseen people", "B", lx=2.2)
bygroup(b, hold, "M", "Mean loading M, held out")
b.set_ylim(0, a.get_ylim()[1])
F.rec("B", hold)
# C AUC summary of runs
A1 = pd.read_csv(RES / "matched_depth_contrasts.csv").query("readout=='M'")
A6 = pd.read_csv(RES / "refit_contrasts.csv")
A3 = pd.read_csv(RES / "unseen_people_contrasts.csv").query("readout=='M'")
WF = pd.read_csv(RES / "unseen_people_within_fold.csv").groupby("seed")[["auc_all", "auc_dm"]].mean()
DS = pd.read_csv(RES / "depth_stratified_contrasts.csv").query("readout=='M'").set_index("contrast")
P = pd.read_csv(RES / "primary_contrasts.csv").query("readout=='M'").set_index("contrast")
c = F.ax(5.38, 0.3, 1.42, 2.95, "Ulcer AUC", "C", lx=4.42)
K = [("ulcer_vs_15_intact", CHECK, -0.14), ("ulcer_vs_6_diabetic", DM, 0.14)]
rows = [("Frozen model", [[P.auc[k]] for k, *_ in K])]
for l, r in (
    ("Matched depth", "matched"),
    ("75% of counts", "0.75"),
    ("50%", "0.5"),
    ("25%", "0.25"),
    ("10%", "0.1"),
):
    rows.append((l, [A1.auc[A1.rule.astype(str).eq(r) & A1.contrast.eq(k)].tolist() for k, *_ in K]))
rows.append(("Depth strata", [[DS.auc[k]] for k, *_ in K]))
for l, r in (
    ("New seeds", "base"),
    ("Count loss", "multinomial"),
    ("KL 0.001", "kl0.001"),
    ("KL 0.1", "kl0.1"),
):
    q = A6[A6.variant.eq(r)]
    rows.append((l, [q.auc15.tolist(), q.auc6.tolist()]))
rows.append(("Held out", [A3.auc[A3.contrast.eq(k) & A3.seed.ne("mean of 3")].tolist() for k, *_ in K]))
rows.append(("Within folds", [WF.auc_all.tolist(), WF.auc_dm.tolist()]))
rc = []
for i, (l, vv) in enumerate(rows):
    assert all(len(v) for v in vv), l
    for (k, cc, dy), v in zip(K, vv):
        c.plot([0.5, np.mean(v)], [i + dy] * 2, color=cc, lw=0.8, alpha=0.35)
        c.scatter(v, [i + dy] * len(v), s=11, color=cc, lw=0, zorder=3)
        rc += [dict(run=l, contrast=k, auc=z) for z in v]
c.axvline(0.5, ymax=0.9, color="black", lw=0.6)
c.set_xlim(0.48, 0.86)
c.spines["left"].set_visible(False)
c.set_yticks(range(len(rows)), [r[0] for r in rows])
c.set_ylim(len(rows) - 0.5, -1.75)
c.tick_params(axis="y", length=0)
c.set_xlabel("AUC of M")
c.legend(
    handles=[
        plt.Line2D([], [], marker="o", ls="", ms=3.8, color=k, mew=0, label=l)
        for k, l in ((CHECK, "Against 15"), (DM, "Against 6"))
    ],
    loc="upper left",
    ncol=2,
    columnspacing=0.6,
    bbox_to_anchor=(-0.06, 1.02),
)
F.rec("C", rc)
# D plasma content
d = F.ax(0.5, 2.4, 1.62, 1.55, "Plasma cell content", "D", lx=0.02)
s = a2.copy()
s["x"] = s.B_plasma.clip(lower=2e-4)
U = s.group.isin(["DFU-H", "DFU-NH"])
lo, hi = max(s.B_plasma[U].min(), s.B_plasma[~U].min()), min(s.B_plasma[U].max(), s.B_plasma[~U].max())
n = s.B_plasma.between(lo, hi).sum()
assert n == 14, n
d.axvspan(max(lo, 2e-4), hi, color="#EDF1F6", lw=0)
d.scatter(100 * s.x, s.M, s=0)
d.clear()
d.set_title("Plasma cell content", loc="left", x=0)
d.axvspan(100 * lo, 100 * hi, color="#EDF1F6", lw=0)
d.scatter(100 * s.x, s.M, s=20, color=s.group.map(GC), lw=0, zorder=3)
d.set_xscale("log")
d.set_xlim(0.014, 40)
d.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
d.minorticks_off()
d.set_xlabel("B/plasma cells (% of cells)")
d.set_ylabel("Mean loading M")
d.set_ylim(0, None)
d.annotate(
    "G16",
    (100 * s.x[s.patient_id.eq(g16)].iloc[0], gM),
    xytext=(-9, 0),
    textcoords="offset points",
    ha="right",
    va="center",
)
F.rec("D", s.drop(columns="x"))
# E adjusted
D = pd.read_csv(RES / "composition_adjusted_contrasts.csv")
e = F.ax(3.12, 2.4, 1.12, 1.55, "Adjusted contrast", "E", lx=2.2)
cov = [
    ("none", "None"),
    ("fibro_UMI", "Depth"),
    ("keratinocyte", "Keratinocytes"),
    ("immune", "All immune"),
    ("B_plasma", "B/plasma"),
]
for i, (k, l) in enumerate(cov):
    for ag, ro, cc, mk, dy in (
        ("15_intact", "M", CHECK, "o", -0.27),
        ("15_intact", "W", "#6FA4D6", "s", -0.09),
        ("6_diabetic", "M", DM, "o", 0.09),
        ("6_diabetic", "W", "#E3A9C5", "s", 0.27),
    ):
        r = D[D.against.eq(ag) & D.readout.eq(ro) & D.adjusted_for.eq(k)].iloc[0]
        e.plot([r.lo, r.hi], [i + dy] * 2, color=cc, lw=1)
        e.scatter(r.rank_diff, i + dy, s=12, marker=mk, color=cc, lw=0, zorder=3)
e.axvline(0, color="black", lw=0.6)
e.set_yticks(range(5), [l for _, l in cov])
e.set_ylim(4.55, -0.55)
e.tick_params(axis="y", length=0)
e.set_xlabel("Rank difference")
F.rec("E", D)
# F refits
x = pd.read_csv(RES / "capacity_refits.csv").query("fit!='frozen'")
al = pd.concat(
    [
        x[["kind", "decoder_match_r", "M_diff", "M_p_exact"]].rename(
            columns=dict(decoder_match_r="r", M_diff="d", M_p_exact="p")
        ),
        A6.assign(kind="specification")[["kind", "match_r", "heal_M", "heal_M_p"]].rename(
            columns=dict(match_r="r", heal_M="d", heal_M_p="p")
        ),
    ]
)
assert len(al) == 26
f = F.ax(5.38, 3.78, 1.42, 1.02, "Healing in refits", "F", lx=4.42)
f.axvspan(0.8, 1.005, color="#EDF1F6", lw=0)
for k, l, cc, mk in (
    ("grid", "Capacity, seed", CHECK, "o"),
    ("diag", "Diagnostic", "#7B3F98", "s"),
    ("spec", "Specification", NON, "D"),
):
    q = al[al.kind.str.startswith(k)]
    f.scatter(q.r, q.d, s=15, marker=mk, color=cc, lw=0, label=l, zorder=3)
f.scatter(1, P["diff"]["healed_vs_not"], marker="*", s=55, color="black", lw=0, zorder=4)
f.axhline(0, color="black", lw=0.6)
f.set_xlim(0.47, 1.02)
f.set_ylim(-0.005, 0.165)
f.set_xlabel("Match with frozen topic")
f.set_ylabel("Healed minus\nnon-healed M")
f.legend(loc="upper left", handletextpad=0.1)
F.rec("F", al)
# G what the high-scoring intact biopsies are made of
g = F.ax(0.5, 5.62, 2.72, 1.02, "Unusual intact biopsies", "H", lx=0.02)
V = [
    ("keratinocyte", "Keratinocyte"),
    ("sweat_gland", "Sweat gland"),
    ("t_cell", "T cell"),
    ("b_plasma", "B/plasma"),
    ("myeloid", "Myeloid"),
    ("endothelial", "Endothelial"),
]
ins = T[T.g.isin(["DM", "H"])]
sp = {"G16": "black", "G1A": "#D9594C", "G3A": "#EDB04A"}
for i, (k, l) in enumerate(V):
    o = ins[~ins.sample_title.isin(sp)]
    g.scatter(i + jit(len(o), 0.17, i), 100 * o[k], s=9, color="#B4BCC8", lw=0)
    g.plot([i - 0.27, i + 0.27], [100 * o[k].median()] * 2, color="#5C6673", lw=1)
    for j, (n_, cc) in enumerate(sp.items()):
        g.scatter(
            i + 0.33,
            100 * ins[k][ins.sample_title.eq(n_)],
            s=20,
            color=cc,
            marker="oDs"[j],
            lw=0,
            zorder=4,
            label=n_ if i == 0 else None,
        )
g.set_xticks(
    range(6), ["Keratin-\nocyte", "Sweat\ngland", "T cell", "B/\nplasma", "Myeloid", "Endo-\nthelial"]
)
g.set_ylabel("% of cells")
g.set_xlim(-0.4, 5.6)
g.legend(loc="upper right", ncol=3, bbox_to_anchor=(1.0, 1.24), columnspacing=0.8, handletextpad=0.1)
F.rec("H", ins)
# G lineages that track the score
b5 = pd.concat([pd.read_csv(RES / "lineage_links.csv"), pd.read_csv(RES / "lineage_links_depth.csv")])
ord_ = [
    "b_plasma",
    "t_cell",
    "myeloid",
    "pericyte_smc",
    "lymphatic_ec",
    "endothelial",
    "mast",
    "melanocyte",
    "keratinocyte",
    "sweat_gland",
]
SH = [
    ("26 people", "26 people", "#1E4F86", "o"),
    ("26 people, status and depth", "Status, depth fixed", "#7FB0DA", "D"),
    ("11 ulcer patients", "11 ulcer patients", HEAL, "s"),
]
u = F.ax(0.5, 4.42, 3.74, 0.72, "Lineages tracking the score", "G", lx=0.02)
u.axhline(0, color="black", lw=0.6)
for j, (k, lb, cc, mk) in enumerate(SH):
    q = b5[b5.people.eq(k)].set_index("lineage").loc[ord_]
    x_ = np.arange(10) + (j - 1) * 0.24
    for xi, r in zip(x_, q.itertuples()):
        u.plot([xi, xi], [0, r.rho], color=cc, lw=1.1, alpha=0.5, zorder=1)
    sg = q.p_over_lineages < 0.05
    u.scatter(x_[sg], q.rho[sg], s=17, color=cc, marker=mk, lw=0, zorder=3)
    u.scatter(x_[~sg], q.rho[~sg], s=13, fc="white", ec=cc, marker=mk, lw=0.8, zorder=3)
u.set_xticks(
    range(10),
    [
        "B/\nplasma",
        "T cell",
        "Myeloid",
        "Mural",
        "Lymph-\natic",
        "Endo-\nthelial",
        "Mast",
        "Melan-\nocyte",
        "Keratin-\nocyte",
        "Sweat\ngland",
    ],
    fontsize=6.4,
)
u.tick_params(axis="x", length=0)
u.set_ylim(-0.75, 0.95)
u.set_yticks([-0.5, 0, 0.5])
u.set_ylabel("Correlation")
u.set_xlim(-0.55, 9.55)
u.legend(
    handles=[plt.Line2D([], [], marker=m_, ls="", ms=3.8, color=c_, mew=0, label=l) for _, l, c_, m_ in SH],
    loc="upper right",
    ncol=3,
    bbox_to_anchor=(1.0, 1.05),
    columnspacing=0.8,
    handletextpad=0.1,
)
F.rec("G", b5)
# I removing B/plasma transcripts
K = pd.read_csv(RES / "carryover.csv")
O = pd.read_csv(RES / "carryover_people.csv")
k = F.ax(3.86, 5.62, 1.02, 1.02, "Transcripts removed", "I", lx=3.36)
k.plot([0, 0.5], [0, 0.5], color="black", lw=0.5, ls=(0, (2, 2)))
k.scatter(O.base, O.removed, s=14, color=O.group.map(GC), lw=0)
k.set_xlim(0, 0.5)
k.set_ylim(0, 0.5)
k.set_xticks([0, 0.2, 0.4])
k.set_yticks([0, 0.2, 0.4])
k.set_xlabel("Mean loading M")
k.set_ylabel("M without B/plasma\ntranscripts")
F.rec("I", O)
# J ulcer contrast of every topic
B6 = (
    pd.read_csv(RES / "all_topics.csv")
    .query("contrast=='ulcer v 15 intact' and cells=='fibroblasts'")
    .set_index("topic")
)
lim = (
    pd.read_csv(RES / "all_topics_limits.csv")
    .set_index(["cells", "contrast"])
    .limit95[("fibroblasts", "ulcer v 15 intact")]
)
o = B6.auc.sort_values(ascending=False).index
m = F.ax(5.34, 5.62, 1.46, 1.02, "All 15 topics", "J", lx=4.96)
m.axhspan(0.5 - lim, 0.5 + lim, color="#EDF1F6", lw=0)
m.axhline(0.5, color="black", lw=0.6)
m.scatter(
    range(15),
    B6.auc[o],
    s=[30 if t_ == 0 else 14 for t_ in o],
    color=[CELL if t_ == 0 else CHECK for t_ in o],
    lw=0,
    zorder=3,
)
m.set_ylim(0, 1)
m.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
m.set_xticks(range(15), o, fontsize=5.8)
m.tick_params(axis="x", length=0)
m.set_xlabel("Topic")
m.set_ylabel("Ulcer v intact AUC", labelpad=1)
F.rec("J", B6.reset_index())
F.save()
