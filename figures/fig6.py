"""Figure 6: what accompanies the score in ulcers, and what happens in acute wounds."""

from style import *
from matplotlib.lines import Line2D

F = Fig(6, 6.62)
a2 = pd.read_csv(RES / "composition_people.csv")
T = pd.read_csv(RES / "specimens.csv")
g16 = T.p[T.sample_title.eq("G16")].iloc[0]
# A plasma cells
d = F.ax(0.5, 0.3, 1.62, 1.55, "Plasma cells", "A", lx=0.02)
s = a2.copy()
s["x"] = s.B_plasma.clip(lower=2e-4)
U = s.group.isin(["DFU-H", "DFU-NH"])
lo, hi = max(s.B_plasma[U].min(), s.B_plasma[~U].min()), min(s.B_plasma[U].max(), s.B_plasma[~U].max())
n = s.B_plasma.between(lo, hi).sum()
assert n == 14, n
d.axvspan(100 * lo, 100 * hi, color="#EDF1F6", lw=0)
d.scatter(100 * s.x, s.M, s=20, color=s.group.map(GC), lw=0, zorder=3)
d.set_xscale("log")
d.set_xlim(0.014, 40)
d.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
d.minorticks_off()
d.set_xlabel("B/plasma cells (% of cells)")
d.set_ylabel("Fibroblast mean M")
d.set_ylim(0, 0.5)
d.annotate(
    "G16",
    (100 * s.x[s.patient_id.eq(g16)].iloc[0], s.M[s.patient_id.eq(g16)].iloc[0]),
    xytext=(-6, 0),
    textcoords="offset points",
    ha="right",
    va="center",
)
d.legend(
    handles=[Line2D([], [], marker="o", ls="", ms=4.2, color=GC[g], mew=0, label=GN[g]) for g in GC],
    loc="upper left",
    handletextpad=0.1,
    fontsize=6.4,
    bbox_to_anchor=(-0.02, 0.9),
)
F.rec("A", s.drop(columns="x"))
# B adjusted
D = pd.read_csv(RES / "composition_adjusted_contrasts.csv")
e = F.ax(3.06, 0.3, 1.2, 1.55, "Adjusted contrast", "B", lx=2.26)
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
F.rec("B", D)
# C ten lineages
b5 = pd.concat([pd.read_csv(RES / "lineage_links.csv"), pd.read_csv(RES / "other_ulcers_lineages.csv")])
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
    ("11 ulcer patients", "11 ulcers", HEAL, "s"),
    ("three cohorts", "22 other ulcers", NON, "D"),
]
u = F.ax(5.18, 0.3, 1.62, 1.55, "Ten lineages", "C", lx=4.42)
u.axvline(0, color="black", lw=0.6)
for j, (k, lb, cc, mk) in enumerate(SH):
    q = b5[b5.people.eq(k)].set_index("lineage").loc[ord_]
    y_ = np.arange(10) + (j - 1) * 0.26
    sg = (q.p_over_lineages < 0.05).to_numpy()
    for yi, r in zip(y_, q.itertuples()):
        u.plot([0, r.rho], [yi, yi], color=cc, lw=1, alpha=0.45, zorder=1)
    u.scatter(q.rho[sg], y_[sg], s=14, color=cc, marker=mk, lw=0, zorder=3)
    u.scatter(q.rho[~sg], y_[~sg], s=9, fc="white", ec=cc, marker=mk, lw=0.7, zorder=3)
u.set_yticks(range(10), [LN[l] for l in ord_], fontsize=6.6)
u.tick_params(axis="y", length=0)
u.set_ylim(9.6, -0.6)
u.set_xlim(-0.72, 0.95)
u.set_xticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"])
u.set_xlabel("Correlation with M")
u.legend(
    handles=[Line2D([], [], marker=m_, ls="", ms=3.8, color=c_, mew=0, label=l) for _, l, c_, m_ in SH],
    loc="lower right",
    bbox_to_anchor=(1.1, 0.0),
    handletextpad=0.1,
    fontsize=6.4,
)
F.rec("C", b5[b5.people.isin([k for k, *_ in SH])])
# D acute wounds: distributions
don = {"PWH26": "#1E4F86", "PWH27": "#4FA69B", "PWH28": "#C2608F"}
C = {"Skin": "#9AA6B4", "Wound1": "#CC4C3B", "Wound7": "#E9A24B", "Wound30": "#4E93BF"}
N = {"Skin": "Intact", "Wound1": "Day 1", "Wound7": "Day 7", "Wound30": "Day 30"}
L = pd.read_parquet(RES / "acute_loadings.parquet")
gr = np.linspace(-2.45, 0, 240)
y1 = 2.52
H1 = 1.62
for j, p in enumerate(don):
    r = F.ax(0.5 + 1.1 * j, y1, 1.0, H1, "Acute wounds" if j == 0 else None, "D" if j == 0 else None, lx=0.02)
    for i, k in enumerate(C):
        v = L.topic_0[L.donor.eq(p) & L.condition.eq(k)]
        y = kde(np.log10(v), gr, 0.16)
        y = 1.35 * y / y.max()
        r.fill_between(gr, 3 - i, 3 - i + y, color=C[k], alpha=0.85, lw=0, zorder=i * 2)
        r.plot(gr, 3 - i + y, color="white", lw=0.7, zorder=i * 2 + 1)
        r.text(0.66, 3 - i + 0.1, f"{len(v):,}", ha="right", fontsize=6.4, zorder=30)
    r.axvline(np.log10(CUT), color="black", lw=0.6, ls=(0, (2, 2)), zorder=20)
    r.set_yticks(np.arange(4) + 0.2, list(N.values())[::-1] if j == 0 else [])
    r.tick_params(axis="y", length=0)
    r.spines["left"].set_visible(False)
    r.set_xlim(-2.45, 0.66)
    r.spines["bottom"].set_bounds(-2.45, 0)
    r.set_ylim(-0.05, 4.75)
    r.set_xticks([-2, -1, 0], ["0.01", "0.1", "1"])
    r.text(0.17, 1.0, f"Donor {j + 1}", transform=r.transAxes, va="top")
    r.plot([0.02, 0.14], [0.965] * 2, transform=r.transAxes, color=don[p], lw=1.6)
    if j == 1:
        r.set_xlabel("Fibroblast loading")
F.rec("D", L.groupby(["donor", "condition"]).topic_0.describe().reset_index())
# E the score and plasma cells over time, one row each
P = pd.read_csv(RES / "acute_plasma_cells.csv")
TT = list(C)
h_ = (H1 - 0.16) / 3
for j, (col, yl, sc, top, yt) in enumerate(
    (
        ("M", "M", 1, 0.38, [0, 0.2]),
        ("W", "W", 1, 0.92, [0, 0.5]),
        ("plasma_b", "B/plasma (%)", 100, 2.5, [0, 1, 2]),
    )
):
    a = F.ax(
        4.36,
        y1 + j * (h_ + 0.08),
        1.0,
        h_,
        "Time course" if j == 0 else None,
        "E" if j == 0 else None,
        lx=3.92,
    )
    for p, cc in don.items():
        z = P[P.donor.eq(p)].set_index("condition")[col].reindex(TT) * sc
        a.plot(range(4), z, color=cc, lw=1.2, marker="o", ms=3.4, mec="white", mew=0.3)
    pk = 1 if j < 2 else 2
    a.axvspan(pk - 0.45, pk + 0.45, color="#F8E9E6" if j < 2 else "#FBF0DD", lw=0, zorder=0)
    a.set_xticks(range(4), ["Intact", "1", "7", "30"] if j == 2 else [])
    a.set_ylim(0, top)
    a.set_yticks(yt, [f"{z:g}" for z in yt])
    a.set_ylabel(yl, labelpad=2)
    a.set_xlim(-0.25, 3.25)
a.set_xlabel("Days after wounding")
F.rec("E", P)
# F genes shared with ulcers, with single intact donors as reference
R = pd.read_csv(RES / "shared_genes.csv")
I = pd.read_csv(RES / "shared_genes_intact_donors.csv")
e = F.ax(5.86, y1, 0.96, H1, "Shared genes", "F", lx=5.5)
D1 = R[R.contrast.str.contains("day1_minus")]
D7 = R[R.contrast.str.contains("day7_minus")]
for i, q in enumerate((D1, D7)):
    for r in q.itertuples():
        e.scatter(
            i + {"PWH26": -0.18, "PWH27": 0, "PWH28": 0.18}[r.contrast[:5]],
            r.shared,
            s=24,
            color=don[r.contrast[:5]],
            lw=0,
            zorder=3,
        )
lo = I[I.score < 0.05]
e.scatter(2 + swarm(lo.overlap_with_ulcer, 0.33, 0.06), lo.overlap_with_ulcer, s=12, color="#9AA6B4", lw=0)
hi = I[I.score >= 0.05]
e.scatter(2 + np.array([-0.13, 0.13]), hi.overlap_with_ulcer, s=14, fc="white", ec="black", lw=0.8)
e.set_xticks(range(3), ["Day 1", "Day 7", "Intact\ndonor"], fontsize=6.5)
e.set_xlim(-0.5, 2.5)
e.set_ylim(-1, 42)
e.set_yticks([0, 10, 20, 30, 40])
e.set_ylabel("Shared with ulcers, of 50", labelpad=1)
F.rec("F", pd.concat([R, I]))
# G genes
y2 = 4.86
d = pd.read_csv(RES / "acute_attribution_differences.csv", index_col=0)
col = ["ulcer_minus_intact"] + [f"{p}_day{k}_minus_intact" for k in (1, 7) for p in don]
f = 100 * d[col] / d[col].abs().sum()
sh = R[R.contrast.eq("all three donors at day 1")].genes.iloc[0].split(", ")
uo = R[R.contrast.str.startswith("ulcer top 20")].genes.iloc[0].split(", ")
ao = R[R.contrast.str.endswith("not in ulcer top 50")].genes.iloc[0].split(", ")
G = sh + uo + ao
V = f.loc[G]
h = F.ax(1.06, y2, 5.4, 1.12, None, "G", lx=0.02)
im = h.imshow(
    V.T.clip(-6, 6),
    aspect="auto",
    cmap=mpl.colors.LinearSegmentedColormap.from_list(
        "d", ["#2E6FA8", "#A9CBE6", "white", "#F0A98F", "#B23A2E"]
    ),
    vmin=-6,
    vmax=6,
)
h.set_xticks(range(len(G)), G, rotation=90, fontsize=6.6)
h.set_yticks(
    range(7),
    ["Ulcers", "Day 1, donor 1", "donor 2", "donor 3", "Day 7, donor 1", "donor 2", "donor 3"],
    fontsize=6.6,
)
h.tick_params(length=0, pad=1.5)
[h.spines[k].set_visible(False) for k in h.spines]
F.f.text(0.4 / W, 1 - (y2 - 0.055) / F.h, "Gained genes", fontsize=7.8, va="bottom")
for x in (len(sh) - 0.5, len(sh) + len(uo) - 0.5):
    h.axvline(x, color="black", lw=0.8)
for yv in (0.5, 3.5):
    h.axhline(yv, color="black", lw=0.8)
for x, l in (
    (len(sh) / 2 - 0.5, "Ulcers and all donors"),
    (len(sh) + len(uo) / 2 - 0.5, "Ulcers"),
    (len(sh) + len(uo) + len(ao) / 2 - 0.5, "Acute only"),
):
    h.text(x, -0.66, l, ha="center", va="bottom", fontsize=6.8)
cb = F.ax(6.54, y2 + 0.06, 0.06, 0.98)
F.f.colorbar(im, cax=cb, ticks=[-6, 0, 6])
cb.tick_params(length=1.5)
cb.set_title("%", fontsize=6.6, pad=3)
F.rec("G", V.reset_index(names="gene"))
F.save()
