"""Figures S1 to S5."""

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
# S5 other kinds of model, published gene sets, fibroblast states, melanocytes
F = SF("S5", 4.45)
O = pd.read_csv(RES / "other_models.csv")
KC = {"topic": "black", "lda": CHECK, "nmf": NON}
KN = {"topic": "Topic model", "lda": "LDA", "nmf": "NMF"}
a = F.ax(0.5, 0.3, 1.5, 1.4, "Ulcers against intact skin", "A", lx=0.02)
for i, k in enumerate(KC):
    q = O[O.model.eq(k)]
    dx = np.linspace(-0.18, 0.18, len(q)) if len(q) > 1 else np.zeros(1)
    a.scatter(i + dx, q.ulcer_15_auc, s=17, color=KC[k], lw=0, zorder=3)
    a.scatter(i + dx, q.ulcer_6_auc, s=15, fc="white", ec=KC[k], lw=0.9, zorder=3)
a.axhline(0.5, color="black", lw=0.6, ls=(0, (2, 2)))
a.set_xlim(-0.5, 2.5)
a.set_ylim(0.45, 1)
a.set_yticks([0.5, 0.75, 1])
a.set_xticks(range(3), KN.values())
a.set_ylabel("AUC")
a.legend(
    handles=[
        plt.Line2D([], [], marker="o", ls="", ms=4, color="#555B66", mfc=m_, label=l)
        for m_, l in (("#555B66", "15 donors"), ("white", "6 diabetic donors"))
    ],
    loc="lower right",
    bbox_to_anchor=(1.03, 0.08),
)
F.rec("A", O[["model", "seed", "ulcer_15_auc", "ulcer_15_p", "ulcer_6_auc", "ulcer_6_p"]])
a = F.ax(2.72, 0.3, 1.55, 1.4, "Healing, by check", "B", lx=2.22)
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
F.rec("B", O[["model", "seed", *cc]])
a = F.ax(5.15, 0.3, 1.55, 1.4, "The 50 largest weights", "C", lx=4.48)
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
F.rec("C", O[["model", "seed", "shared_top50", "top50_that_lower"]])
U5 = pd.read_csv(RES / "published_scores_auc.csv", index_col=0)
B1, B2 = U5["whole blood"], U5["classical monocytes"]
a = F.ax(0.5, 2.62, 1.5, 1.4, "Hallmark sets, lupus blood", "D", lx=0.02)
hi = ["INTERFERON_ALPHA_RESPONSE", "INTERFERON_GAMMA_RESPONSE"]
o_ = ~B1.index.isin(hi)
a.scatter(B1[o_], B2[B1.index][o_], s=9, color="#A9B4C2", lw=0)
a.scatter(B1[hi], B2[hi], s=20, color=CELL, lw=0, zorder=3)
[a.axhline(0.5, color="black", lw=0.5, ls=(0, (2, 2))), a.axvline(0.5, color="black", lw=0.5, ls=(0, (2, 2)))]
a.annotate("IFN-α", (B1[hi[0]], B2[hi[0]]), xytext=(-3, 3), textcoords="offset points", ha="right")
a.annotate("IFN-γ", (B1[hi[1]], B2[hi[1]]), xytext=(-4, -8), textcoords="offset points", ha="right")
a.set_xlim(0.18, 0.86)
a.set_ylim(0.18, 0.86)
a.set_xticks([0.2, 0.5, 0.8])
a.set_yticks([0.2, 0.5, 0.8])
a.set_xlabel("AUC, all blood cells")
a.set_ylabel("AUC, classical monocytes")
F.rec("D", U5.reset_index())
Z = pd.read_csv(RES / "fibroblast_states.csv")
a = F.ax(3.18, 2.62, 1.1, 1.4, "Fibroblast states", "E", lx=2.22)
SN = {"FB-I": "FB-I: POSTN", "FB-II": "FB-II: CCL19", "FB-III": "FB-III: LEPR", "FB-prolif": "Proliferating"}
for i, k in enumerate(SN):
    q = Z[Z.state.eq(k)].set_index("reference")
    r = q.loc["ig_low"]
    a.barh(i, 100 * r.matched_p95, 0.62, color="#E3E6EA", lw=0)
    a.plot([100 * r.matched_median] * 2, [i - 0.31, i + 0.31], color="#7F8794", lw=1)
    a.scatter(100 * r.share, i, s=20, color=NON if r.p < 0.05 else CHECK, lw=0, zorder=3)
    a.text(17.2, i, f"{r.p:.3f}", va="center", ha="left", fontsize=6.4)
a.text(17.2, -0.72, "p", va="center", ha="left")
a.set_yticks(range(4), SN.values())
a.set_ylim(3.5, -0.5)
a.set_xlim(0, 16)
a.set_xticks([0, 5, 10, 15])
a.set_xlabel("Attribution (%)")
a.tick_params(axis="y", length=0)
F.rec("E", Z)
q = pd.read_csv(RES / "melanocyte_people.csv").query("melanocyte_size >= 10")
a = F.ax(5.15, 2.62, 1.55, 1.4, "Two lineages of one person", "F", lx=4.62)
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
F.rec("F", q)
F.save()
