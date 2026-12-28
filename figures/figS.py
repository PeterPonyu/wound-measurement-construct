"""Figures S1 to S6."""

from style import *

NM = {"DFU-H": "Healed", "DFU-NH": "Non-healed", "DM": "Diabetic intact", "H": "Non-diabetic"}
g = pd.read_csv(RES / "specimens.csv").drop_duplicates("p").set_index("p").g


class SF(Fig):
    def save(s):
        s.f.savefig(OUT / f"figure-{s.n}.pdf")
        s.f.savefig(OUT / f"figure-{s.n}.png", dpi=130)
        plt.close(s.f)
        print(s.n)


# S1 discrimination within one cohort, paired sites
F = SF("S1", 3.75)
A = pd.read_csv(RES / "held_pairs_summary.csv")
C = pd.read_csv(RES / "held_pairs.csv")
D = pd.read_csv(RES / "paired_sites.csv")
col = {"Win": CHECK, "Tie": "#D3D7DE", "Loss": CELL}
b = F.ax(0.95, 0.3, 5.0, 0.85, "Held patient pairs", "A", lx=0.02)
ml = list(A.label)
C["pair"] = C.fold
for r in C.itertuples():
    b.add_patch(Rectangle((r.pair - 0.45, ml.index(r.method) - 0.42), 0.9, 0.84, fc=col[r.credit], ec="none"))
b.set_xlim(-0.6, 27.6)
b.set_ylim(3.5, -0.5)
b.set_yticks(range(4), ["Topic 0", "Marker module", "PCA", "NMF"])
b.set_xticks([0, 9, 18, 27], ["1", "10", "19", "28"])
b.set_xlabel("Held-out healed / non-healed pair")
b.tick_params(axis="y", length=0)
[b.spines[k].set_visible(False) for k in b.spines]
for i, r in enumerate(A.itertuples()):
    b.text(28.1, i, f"{r.wins} / {r.ties} / {r.losses}", va="center")
b.text(28.1, -0.75, "Win / tie / loss")
F.rec("A", C[["fold", "method", "credit"]])
for j, (k, l) in enumerate((("All cells", "All cells"), (D.readout.unique()[1], "Fibroblasts"))):
    a = F.ax(0.95 + 2.6 * j, 1.98, 1.75, 1.35, l, "BC"[j], lx=0.45 + 2.6 * j)
    q = D[D.readout.eq(k)].pivot(index="patient", columns="site", values="value")
    for p, r in q.iterrows():
        cc = GC[g[p]]
        a.plot(
            [0, 1],
            [r.Forearm, r.Foot],
            color=cc,
            lw=1.1,
            marker="o",
            ms=4.2,
            mfc=cc if g[p].startswith("DFU") else "white",
            mec=cc,
            mew=0.9,
        )
    a.set_xticks([0, 1], ["Forearm", "Foot"])
    a.set_xlim(-0.25, 1.25)
    a.set_ylabel("Mean loading")
    a.set_ylim(0, None)
    F.rec("BC"[j], q.reset_index())
pp = [k for k in GC if (g[D.patient.unique()] == k).any()]
a.legend(
    handles=[
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="-",
            ms=4.2,
            color=GC[k],
            mfc=GC[k] if k.startswith("DFU") else "white",
            label=NM[k] + (" (foot is an ulcer)" if k.startswith("DFU") else ""),
        )
        for k in pp
    ],
    loc="upper left",
    bbox_to_anchor=(1.05, 1),
)
F.save()
# S2 technical controls
F = SF("S2", 5.55)
B = pd.read_csv(RES / "matched_counts.csv")
K = pd.read_csv(RES / "transcript_exclusion.csv")
T = pd.read_csv(RES / "thinning_transitions.csv")
R = pd.read_csv(RES / "thinning_healing.csv")
a = F.ax(0.5, 0.3, 1.45, 1.35, "Matched panel depth", "A", lx=0.02)
a.plot([0, 1], [0, 1], color="black", lw=0.5, ls=(0, (2, 2)))
a.scatter(B.before, B.after, s=15, color=CHECK, lw=0)
a.set_xlabel("W before")
a.set_ylabel("W after")
a.set_xlim(-0.03, 1)
a.set_ylim(-0.03, 1)
F.rec("A", B)
a = F.ax(3.0, 0.3, 1.3, 1.35, "One or two components", "B", lx=2.2)
a.barh(range(4), K.value, 0.7, color=[CHECK if v > 0 else NON for v in K.value], lw=0)
a.axvline(0, color="black", lw=0.6)
a.set_yticks(range(4), ["All", "Immune-free", "Immune residual", "Placebo residual"])
a.set_ylim(3.6, -0.6)
a.tick_params(axis="y", length=0)
a.set_xlabel("BIC, one minus two components")
F.rec("B", K)
for i, r in K.iterrows():
    a.text(max(r.value, 0) + 1.5, i, f"{r.value:.1f}", va="center")
a.set_xlim(-12, 72)


def rate(ax, y, yl, dec, top, yt):
    x = T.rate * 100
    ax.scatter(x[T.rate < 1], y[T.rate < 1], s=13, color=CHECK, lw=0, zorder=3)
    m = y.groupby(T.rate).mean()
    ax.plot(m.index * 100, m, color="#8FB4D6", lw=1)
    ax.scatter(100, y[T.rate.eq(1)], s=18, color="black", lw=0, zorder=4)
    ax.set_xlabel("Counts kept (%)")
    ax.set_ylabel(yl)
    ax.set_ylim(0, top)
    ax.set_yticks(yt)
    ax.set_xticks([10, 25, 50, 75, 100])
    v = y[T.rate.eq(0.1)]
    ax.annotate(
        f"{v.min():{dec}}–{v.max():{dec}}" if v.min() != v.max() else f"{v.min():{dec}}",
        (10, v.mean()),
        xytext=(6, 2),
        textcoords="offset points",
        fontsize=6.6,
    )


a = F.ax(5.2, 0.3, 1.55, 1.35, "Cells passing", "C", lx=4.72)
rate(a, 100 * T.original_qc_retention_fraction, "Original cells kept (%)", ".1f", 105, [0, 50, 100])
a = F.ax(0.5, 2.18, 1.45, 1.25, "Changed lineage", "D", lx=0.02)
rate(a, 100 * T.common_qc_lineage_change_fraction, "Cells (%)", ".1f", 18, [0, 5, 10, 15])
a = F.ax(2.85, 2.18, 1.45, 1.25, "No detected marker", "E", lx=2.35)
rate(a, T.current_qc_zero_marker_cells.astype(float), "Cells", ",.0f", 1700, [0, 500, 1000, 1500])
F.rec("C-E", T)
a5 = R[R.rate.eq(1)]
cs = {"Fibroblast mean": ("M", CHECK), "High-state fraction": ("W", "#6FA4D6"), "Composition": ("F", NON)}
for j, (lo, hi, yl, t, u) in enumerate(
    (
        ("difference_min", "difference_max", "Healed minus non-healed", "Healing difference", 0.2),
        ("exact_p_min", "exact_p_max", "Exact p", "Healing p", 0.55),
    )
):
    a = F.ax(
        [5.2, 0.5][j], [2.18, 4.0][j], [1.3, 1.45][j], 1.25 if j == 0 else 1.1, t, "FG"[j], lx=[4.72, 0.02][j]
    )
    for r, (l, cc) in cs.items():
        q = R[R.readout.eq(r)].sort_values("rate")
        a.fill_between(q.rate * 100, q[lo], q[hi], color=cc, alpha=0.35, lw=0)
        a.plot(q.rate * 100, (q[lo] + q[hi]) / 2, color=cc, lw=1)
        v = q[lo].iloc[-1]
        a.scatter(100, v, s=14, color=cc, lw=0, zorder=4)
        a.text(104, v, f"{l} {v:.3f}", va="center", fontsize=6.6)
    a.set_ylim(0, u)
    a.set_xticks([10, 25, 50, 75, 100])
    a.set_xlabel("Counts kept (%)")
    a.set_ylabel(yl, fontsize=6.8)
F.rec("F-G", R.replace({"High-state fraction": "Above-cut fraction"}))
T1 = pd.read_csv(RES / "matched_depth_specimens.csv")
a = F.ax(3.2, 4.0, 3.55, 1.1, "Depth before and after matching", "H", lx=2.72)
n0 = T1[T1.rule.eq("none")].drop_duplicates("gsm").set_index("gsm").sort_values("umi")
m0 = T1[T1.rule.eq("matched")].groupby("gsm").umi.agg(["min", "max", "mean"]).loc[n0.index]
xx = np.arange(len(n0))
a.scatter(xx, n0.umi, s=13, color=n0.group.map(GC), lw=0)
a.scatter(xx, m0["mean"], s=9, marker="D", color="black", lw=0)
a.set_ylabel("Median fibroblast counts")
a.set_xlabel("33 foot specimens")
a.set_xticks([])
a.set_ylim(0, None)
F.rec("H", n0.reset_index()[["gsm", "group", "umi"]])
F.save()
# S3 refits
F = SF("S3", 4.75)
H = pd.read_csv(RES / "refit_topic_matches.csv")
S = pd.read_csv(RES / "refit_ranges.csv")
L = pd.read_csv(RES / "density_models.csv")
fits = [f"K{k} / {s}" for k in (10, 15, 20) for s in range(3)]
Z = (
    H[H.row_kind.eq("reference_topic")]
    .pivot(index="fit", columns="reference_topic", values="assigned_correlation")
    .loc[fits]
)
assert Z.isna().sum().sum() == 15
a = F.ax(0.95, 0.3, 3.1, 1.75, "Matched topics", "A", lx=0.02)
cm = mpl.colors.LinearSegmentedColormap.from_list("c", ["#F2E3C6", "#8DB9D8", "#1E4F86"])
cm.set_bad("#E3E5E9")
im = a.imshow(Z, aspect="auto", cmap=cm, vmin=0.4, vmax=1)
a.set_yticks(range(9), [f"K = {f[1:3]}, seed {f[-1]}" for f in fits])
a.set_xticks(range(0, 15, 2))
a.set_xlabel("Reference topic")
a.tick_params(length=0)
[a.spines[k].set_visible(False) for k in a.spines]
for i in range(9):
    a.text(
        0,
        i,
        f"{Z.iloc[i, 0]:.2f}",
        ha="center",
        va="center",
        fontsize=5.6,
        color="white" if Z.iloc[i, 0] > 0.85 else "black",
    )
cb = F.ax(4.15, 0.5, 0.07, 1.0)
F.f.colorbar(im, cax=cb, ticks=[0.4, 0.7, 1])
cb.set_title("r", fontsize=6.8, pad=3)
F.rec("A", Z.reset_index())
for j, (m, l) in enumerate((("Mean loading", "Range of M"), ("Fraction above cut", "Range of W"))):
    a = F.ax(
        5.05, 0.3 + 0.98 * j, 1.75, 0.72, "Seed ranges" if j == 0 else None, "B" if j == 0 else None, lx=4.6
    )
    q = S[S.readout_scope.eq("fibroblast_only") & S.metric.eq(m)]
    for i, k in enumerate((10, 15, 20)):
        v = q[q.K.eq(k)]
        a.scatter(
            i + swarm(v.range_over_available_seeds, 0.32, 0.05),
            v.range_over_available_seeds,
            s=8,
            color=v.patient_id.map(g).map(GC),
            lw=0,
        )
    a.set_xticks(range(3), ["K = 10", "K = 15", "K = 20"] if j else [])
    a.set_ylabel(l)
    a.set_ylim(0, None)
F.rec("B", S)
for j, (k, t) in enumerate(
    (("M1_vs_C1", "Mixture against fixed spread"), ("M1_vs_C2", "Mixture against own spread"))
):
    a = F.ax(0.5 + 3.35 * j, 2.75, 2.95, 1.5, t, "CD"[j], lx=0.02 + 3.4 * j)
    q = L[L.comparison.eq(k)]
    i = 0
    ii = []
    for K_ in (10, 15, 20):
        for s in range(3):
            v = q[q.K.eq(K_) & q.seed.eq(s)].difference_nats_per_cell
            a.scatter(i + swarm(v, 0.3, 0.03), v, s=6, color="#8FB4D6", lw=0)
            a.scatter(i, v.median(), marker="D", s=20, color="black", lw=0, zorder=4)
            ii.append(i)
            i += 1
        i += 0.6
    a.axhline(0, color="black", lw=0.6)
    a.set_xticks([ii[1], ii[4], ii[7]], ["K = 10", "K = 15", "K = 20"])
    a.set_ylim(-0.75, 1.4)
    a.set_ylabel("Nats per held cell")
    a.text(
        1,
        0.98,
        f"{(q.difference_nats_per_cell > 0).sum()} of {len(q)} above zero",
        transform=a.transAxes,
        ha="right",
        va="top",
    )
F.rec("C-D", L[L.comparison.isin(["M1_vs_C1", "M1_vs_C2"])])
F.save()
# S4 covariates, markers, sizes of the gene sets on the independent arrays
F = SF("S4", 3.55)
V = pd.read_csv(RES / "covariates.csv")
V["k"] = V.original20_rho.abs()
q = V.sort_values("k", ascending=False).head(15).iloc[::-1]
a = F.ax(1.35, 0.3, 1.75, 2.55, "Fifteen of 31 covariates", "A", lx=0.02)
y = np.arange(15)
for i, r in enumerate(q.itertuples()):
    a.plot([r.original20_omission_min, r.original20_omission_max], [i + 0.16] * 2, color=CHECK, lw=1)
    a.plot([r.omission_min, r.omission_max], [i - 0.16] * 2, color=NON, lw=1)
    a.scatter(r.original20_rho, i + 0.16, s=11, color=CHECK, lw=0, zorder=3)
    a.scatter(r.rho, i - 0.16, s=11, color=NON, lw=0, zorder=3)
a.axvline(0, color="black", lw=0.6)
a.set_yticks(
    y,
    [
        {
            "frac_b_plasma": "B/plasma share",
            "tech_ptprc_pos": "PTPRC-positive",
            "tech_umi": "Median counts",
            "frac_sweat_gland": "Sweat gland share",
            "frac_t_cell": "T cell share",
            "frac_keratinocyte": "Keratinocyte share",
        }.get(z, str(z).replace("fib_mean_topic_", "Topic ").replace("_", " "))
        for z in q.covariate
    ],
    fontsize=6.4,
)
a.tick_params(axis="y", length=0)
a.set_xlabel("Correlation with W")
a.set_xlim(-1, 1)
a.legend(
    handles=[
        plt.Line2D([], [], marker="o", ls="-", ms=3, color=k, mew=0, label=l)
        for k, l in ((CHECK, "20 people"), (NON, "11 ulcers"))
    ],
    loc="upper left",
    bbox_to_anchor=(-0.5, -0.1),
    ncol=2,
)
F.rec("A", V)
m = pd.read_csv(RES / "published_marker_curve.csv")
a = F.ax(4.05, 0.3, 2.7, 0.95, "Published markers and loading", "B", lx=3.5)
a.plot(m.median_topic0_loading, m.module_positive_fraction, color=CHECK, lw=1, marker="o", ms=2.4, mew=0)
a.set_xscale("log")
a.set_xticks([0.01, 0.1, 0.5], ["0.01", "0.1", "0.5"])
a.minorticks_off()
a.set_xlabel("Topic 0 loading")
a.set_ylabel("Marker score positive")
a.set_ylim(0, 1)
a.axvline(CUT, color="black", lw=0.6, ls=(0, (2, 2)))
F.rec("B", m)
z = pd.read_csv(RES / "array_contrasts.csv")
a = F.ax(4.05, 2.05, 2.7, 0.8, None, "C", lx=3.5)
a.set_title("List size", loc="left", x=0)
for k, cc, dx in (("attribution", CHECK, -0.12), ("decoder", NON, 0.12)):
    for c_, fl in (("6 ulcers v 6 intact", True), ("6 ulcers v 3 diabetic intact", False)):
        v = z[z.contrast.eq(c_)].set_index("score").auc
        yv = [v[f"{k} {n}"] for n in (10, 20, 50, 100)]
        a.plot(
            np.arange(4) + dx,
            yv,
            color=cc,
            lw=1,
            ls="-" if fl else (0, (3, 1.5)),
            marker="o",
            ms=4.2,
            mfc=cc if fl else "white",
            mec=cc,
            label=f"{k.capitalize()}, {'6' if fl else '3 diabetic'} intact",
        )
a.axhline(0.5, color="black", lw=0.6)
a.set_xticks(range(4), ["10", "20", "50", "100"])
a.set_xlabel("Genes in the set")
a.set_ylabel("Ulcer AUC")
a.set_ylim(0, 1)
a.legend(
    handles=[
        plt.Line2D([], [], color=c0, mfc=m0, mec=c0, marker="o", ms=4, lw=l0, label=t0)
        for c0, m0, l0, t0 in (
            (CHECK, CHECK, 1, "Attribution"),
            (NON, NON, 1, "Decoder"),
            ("#5C6673", "#5C6673", 0, "6 intact"),
            ("#5C6673", "white", 0, "3 diabetic"),
        )
    ],
    loc="lower right",
    fontsize=6.2,
    ncol=4,
    columnspacing=0.9,
    handletextpad=0.3,
    handlelength=1.4,
    bbox_to_anchor=(1.03, 0.97),
)
F.rec("C", z)
F.save()
# S5 other kinds of model, melanocytes
F = SF("S5", 2.3)
O = pd.read_csv(RES / "other_models.csv")
KC = {"topic": "black", "lda": CHECK, "nmf": NON}
KN = {"topic": "Topic model", "lda": "LDA", "nmf": "NMF"}
a = F.ax(0.5, 0.3, 1.55, 1.4, "Healing, by check", "A", lx=0.02)
cc = ["healing_gsm_p_mean", "healing_patient_id_p_mean", "family_fibroblasts_p"]
for r in O.itertuples():
    a.plot(range(3), [getattr(r, c) for c in cc], color=KC[r.model], lw=1, marker="o", ms=3.6, mew=0)
a.axhline(0.05, color="black", lw=0.6, ls=(0, (2, 2)))
a.set_yscale("log")
a.set_ylim(0.003, 1.3)
a.set_yticks([0.01, 0.05, 0.1, 1], ["0.01", "0.05", "0.1", "1"])
a.minorticks_off()
a.set_xlim(-0.2, 2.2)
a.set_xticks(range(3), ["Biopsies", "Patients", "Patients,\nsearch"])
a.set_ylabel("p")
a.legend(
    handles=[plt.Line2D([], [], color=KC[k], lw=1.2, label=KN[k]) for k in KC],
    loc="lower right",
    bbox_to_anchor=(1.04, -0.02),
)
F.rec("A", O[["model", "seed", *cc]])
a = F.ax(2.98, 0.3, 1.55, 1.4, "The 50 largest weights", "B", lx=2.3)
y = np.arange(len(O))
s1, s3 = O.shared_top50, O.top50_that_lower
s2 = 50 - s1 - s3
for v, l0, c_, t in (
    (s1, 0 * s1, CHECK, "Largest effects"),
    (s2, s1, "#C9D8E6", "Smaller effects"),
    (s3, s1 + s2, NON, "Lower the score"),
):
    a.barh(y, v, 0.74, left=l0, color=c_, lw=0, label=t)
    [
        a.text(
            x0 + w / 2,
            j,
            str(int(w)),
            ha="center",
            va="center",
            fontsize=6.2,
            color="white" if c_ != "#C9D8E6" else "black",
        )
        for j, (x0, w) in enumerate(zip(l0, v))
    ]
a.set_yticks(y, [KN[r.model] + ("" if r.model == "topic" else f" {r.seed + 1}") for r in O.itertuples()])
a.set_ylim(6.5, -0.5)
a.set_xlim(0, 50)
a.set_xticks([0, 25, 50])
a.set_xlabel("Genes")
a.tick_params(axis="y", length=0)
a.legend(
    loc="upper center",
    bbox_to_anchor=(0.38, -0.23),
    ncol=3,
    columnspacing=0.7,
    handlelength=0.7,
    fontsize=6.2,
)
F.rec("B", O[["model", "seed", "shared_top50", "top50_that_lower"]])
q = pd.read_csv(RES / "melanocyte_people.csv").query("melanocyte_size >= 10")
a = F.ax(5.25, 0.3, 1.55, 1.4, "Two lineages of one person", "C", lx=4.74)
for k in GC:
    z = q[q.group.eq(k)]
    a.scatter(
        z.fibroblast_mean,
        z.melanocyte_mean,
        s=17,
        fc=GC[k] if k.startswith("DFU") else "white",
        ec=GC[k],
        lw=0.9,
        label=NM[k],
    )
a.set_xlim(-0.02, 0.5)
a.set_ylim(0, 0.36)
a.set_xticks([0, 0.2, 0.4])
a.set_yticks([0, 0.1, 0.2, 0.3])
a.set_xlabel("Mean loading, fibroblasts")
a.set_ylabel("Mean loading, melanocytes")
a.legend(loc="upper right", bbox_to_anchor=(1.05, 1.04), fontsize=6.2, handletextpad=0.1)
F.rec("C", q)
F.save()
# S6 lineage markers, fibroblast clusters and acute-wound subtypes
F = SF("S6", 3.95)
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
    "KRT10",
    "LYZ",
    "CD3D",
    "MS4A1",
    "PECAM1",
    "CCL21",
    "RGS5",
    "TPSAB1",
    "DCD",
]
k["celltype"] = k.celltype.replace(
    {
        "Fibro.": "Fibroblast",
        "Keratin.": "Keratinocyte",
        "Lymph EC": "Lymphatic",
        "Lymphatic EC": "Lymphatic",
        "Blood EC": "Endothelial",
        "Melano.": "Melanocyte",
        "Gland": "Sweat gland",
    }
)
O_ = [
    "Fibroblast",
    "Melanocyte",
    "Mural",
    "Keratinocyte",
    "Endothelial",
    "Lymphatic",
    "Myeloid",
    "T cell",
    "B/plasma",
    "Mast",
    "Sweat gland",
]
assert set(O_) == set(k.celltype) and set(G) == set(k.gene), sorted(set(k.celltype) ^ set(O_))
h = F.ax(0.86, 0.3, 3.0, 1.5, "Marker genes", "A", lx=0.02)
s = h.scatter(
    k.gene.map(G.index),
    k.celltype.map(O_.index),
    s=np.where(k.detected_fraction < 0.01, 0, 2 + 58 * k.detected_fraction),
    c=k.scaled,
    cmap=mpl.colors.LinearSegmentedColormap.from_list("m", ["#E9EEF3", "#8DB9D8", "#2E7DB8", "#12365E"]),
    vmin=0,
    vmax=1,
    lw=0.25,
    ec="#4A5560",
)
h.set_xticks(range(len(G)), G, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.6)
h.set_yticks(range(len(O_)), O_)
h.set_ylim(len(O_) - 0.4, -0.6)
h.set_xlim(-0.6, len(G) - 0.4)
h.tick_params(length=0)
[h.spines[q].set_visible(False) for q in h.spines]
h.legend(
    handles=[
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
    ],
    loc="upper left",
    bbox_to_anchor=(1.0, 1.06),
    title="Detected",
    title_fontsize=6.6,
    labelspacing=0.45,
)
cb = F.ax(4.02, 1.3, 0.06, 0.42)
F.f.colorbar(s, cax=cb, ticks=[0, 1])
cb.set_title("Scaled", fontsize=6.6, pad=3)
cb.tick_params(length=1.5)
F.rec("A", k)
m = pd.read_parquet(RES / "fibroblast_umap.parquet")
hit = m.cluster.eq(5)
assert hit.sum() == 1916
h = F.ax(4.86, 0.3, 1.94, 1.86, "Fibroblast clusters", "B", lx=4.62)
pal = dict(
    zip(
        range(14),
        [
            "#B9C8D8",
            "#9FB8CE",
            "#D5D0B9",
            "#C3BEDA",
            "#AED2C6",
            "#D9594C",
            "#E3CDB0",
            "#AAB6C8",
            "#C6D8BC",
            "#DDBFCB",
            "#B3C9CF",
            "#CBCBD8",
            "#C3D1AE",
            "#AFB4D2",
        ],
    )
)
r = np.random.default_rng(2).permutation(len(m))
h.scatter(m.x.iloc[r], m.y.iloc[r], s=0.5, c=m.cluster.iloc[r].map(pal), lw=0, rasterized=True)
h.axis("off")
z = m[hit]
h.annotate(
    "Marker cluster",
    (z.x.median(), z.y.median()),
    xytext=(0.02, -0.03),
    textcoords="axes fraction",
    arrowprops=dict(arrowstyle="-", lw=0.5),
    va="center",
)
mk = pd.read_csv(RES / "clusters.csv", index_col=0)
G6 = ["MMP1", "MMP3", "MMP11", "HIF1A", "CHI3L1", "TNFAIP6"]
o = mk.mean_z.sort_values(ascending=False).index
zz = (mk[G6] / mk[G6].max()).loc[o]
p = F.ax(0.86, 2.62, 1.9, 1.05, "Published markers", "C", lx=0.02)
im = p.imshow(
    zz.T,
    aspect="auto",
    cmap=mpl.colors.LinearSegmentedColormap.from_list("m", ["#F1F3F6", "#F0B08A", "#D9594C", "#7E1F33"]),
    vmin=0,
    vmax=1,
)
p.set_yticks(range(6), G6)
p.set_xticks(range(14), range(1, 15), fontsize=6.4)
p.set_xlabel("Cluster, by marker score")
p.tick_params(length=0)
[p.spines[q].set_visible(False) for q in p.spines]
p.add_patch(Rectangle((-0.5, -0.5), 1, 6, fill=False, ec="black", lw=1, clip_on=False))
cb = F.ax(2.82, 2.72, 0.05, 0.7)
F.f.colorbar(im, cax=cb, ticks=[0, 1])
cb.tick_params(length=1.5)
F.rec("C", mk.loc[o].reset_index(names="cluster"))
don = {"PWH26": "#1E4F86", "PWH27": "#4FA69B", "PWH28": "#C2608F"}
TT = ["Skin", "Wound1", "Wound7", "Wound30"]
c = pd.read_parquet(RES / "acute_cells.parquet")
c = c[c.author_main.eq("Fibroblast")]
s = c.groupby(["author_sub", "condition", "donor"]).topic_0.agg(["mean", "size"]).reset_index()
s = s[s["size"] >= 10]
subs = list(c.author_sub.value_counts().index[:4])
for j, u in enumerate(subs):
    a = F.ax(
        3.78 + 0.78 * j,
        2.62,
        0.7,
        1.05,
        "Acute-wound subtypes" if j == 0 else None,
        "D" if j == 0 else None,
        lx=3.3,
    )
    q = s[s.author_sub.eq(u)]
    for i, (d_, cc) in enumerate(don.items()):
        z = q[q.donor.eq(d_)].set_index("condition")["mean"].reindex(TT)
        a.plot(
            range(4), z, color=cc, lw=1.2, marker="o", ms=3.4, mec="white", mew=0.3, label=f"Donor {i + 1}"
        )
    a.set_ylim(0, 0.52)
    a.set_yticks([0, 0.25, 0.5], ["0", "0.25", "0.5"] if j == 0 else [])
    a.set_xticks(range(4), ["0", "1", "7", "30"])
    a.set_xlim(-0.2, 3.2)
    a.text(0.97, 0.99, u, transform=a.transAxes, ha="right", va="top", fontsize=6.6)
    if j == 0:
        a.set_ylabel("Mean loading")
    if j == 1:
        a.set_xlabel("Days after wounding (0, intact skin)", x=1.05)
a.legend(
    loc="lower right",
    bbox_to_anchor=(1.06, 1.0),
    ncol=3,
    columnspacing=0.8,
    handlelength=1.2,
    handletextpad=0.4,
)
F.rec("D", s)
F.save()
