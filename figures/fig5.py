"""Figure 5: healing and ulceration, person by person."""

from style import *
from matplotlib.lines import Line2D

F = Fig(5, 7.62)
t = pd.read_csv(RES / "specimens.csv")
pe = pd.read_csv(RES / "people_readouts.csv")
cl = pd.read_csv(RES / "cluster_people.csv").set_index("patient_id").F
pe["cluster"] = pe.patient_id.map(cl)
wc = "W_0.1843"
prim = pd.concat(
    [pd.read_csv(RES / "primary_contrasts.csv"), pd.read_csv(RES / "composition_contrasts.csv")]
).set_index(["contrast", "readout"])
LB = "#6FA4D6"
# A every person, four readouts
rec = []
for j, (col, sc, ttl, yl, k) in enumerate(
    (
        ("M", "M", "Fibroblast mean", "M", 1),
        (wc, "W", "Above-cut fraction", "W", 1),
        ("F", "fibroblast", "Fibroblast share", "F", 1),
        ("cluster", None, "Marker cluster", "Fibroblasts (%)", 100),
    )
):
    a = F.ax(0.5 + 1.66 * j, 0.5, 1.32, 1.28, ttl, "A" if j == 0 else None, lx=0.02)
    for i, g in enumerate(GC):
        q = pe[pe.group.eq(g)].sort_values(col).reset_index(drop=True)
        xx = i + swarm(q[col], 0.27, 0.05)
        a.plot([i - 0.38, i + 0.38], [k * q[col].mean()] * 2, color="black", lw=1.2, zorder=3)
        for x0, pid, v in zip(xx, q.patient_id, q[col]):
            s = t[t.p.eq(pid)]
            if sc and len(s) > 1 and g.startswith("DFU"):
                for sg, w in zip((-1, 1), s[sc]):
                    a.plot([x0, x0 + 0.2 * sg], [v, w], color=GC[g], lw=0.7)
                    a.scatter(x0 + 0.2 * sg, w, s=11, fc="white", ec=GC[g], lw=0.8, zorder=4)
        a.scatter(xx, k * q[col], s=19, color=GC[g], lw=0, zorder=5)
        rec.append(q[["patient_id", "group", "n_fib"]].assign(readout=ttl, value=q[col]))
    a.set_xticks(range(4), ["7", "4", "6", "9"])
    a.set_xlabel("People", labelpad=1)
    a.tick_params(axis="x", length=0)
    a.set_xlim(-0.55, 3.55)
    a.set_ylabel(yl, labelpad=1.5)
    a.set_ylim(0, None)
F.f.legend(
    handles=[
        Line2D([], [], marker="o", ls="", ms=4.6, color=GC[g], mew=0, label=l)
        for g, l in (
            ("DFU-H", "Healed ulcer"),
            ("DFU-NH", "Non-healed ulcer"),
            ("DM", "Intact, diabetic"),
            ("H", "Intact, non-diabetic"),
        )
    ]
    + [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=3.6,
            mfc="white",
            mec="#5C6673",
            mew=0.8,
            label="One of two ulcer biopsies",
        )
    ],
    ncol=5,
    loc="upper left",
    bbox_to_anchor=(0.44 / W, 1 - 0.0 / F.h),
    columnspacing=1.1,
    handletextpad=0.1,
)
F.rec("A", pd.concat(rec))
# B unit of analysis
Y2 = 2.42
H2 = 1.62
e5 = pd.read_csv(RES / "published_marker_contrasts.csv")
q = e5.set_index(["contrast", "readout"]).p_exact_mean_difference
I = {"M": (0.0894, 0.3121), "W": (0.1199, 0.3697), "F": (0.2697, 0.4697)}
for r in ("R1", "R2", "R3"):
    I[r] = tuple(q[(f"healed vs non-healed {w}", r)] for w in ("specimens (9 vs 5)", "patients (7 vs 4)"))
assert abs(q[("healed vs non-healed specimens (9 vs 5)", "M")] - I["M"][0]) < 1e-3
d = F.ax(0.5, Y2, 0.88, H2, "Unit of analysis", "B", lx=0.02)
for k, (p1, p2) in I.items():
    d.plot(
        [0, 1],
        [p1, p2],
        color=CHECK if k in "MWF" else "#D08A1D",
        lw=1.1,
        marker="o",
        ms=3.8,
        mec="white",
        mew=0.4,
    )
for k, l in (("F", "F"), ("W", "W"), ("M", "M"), ("R2", "Markers")):
    d.text(1.09, I[k][1] * {"F": 1.12, "M": 0.86}.get(k, 1), l, va="center")
d.axhline(0.05, color="black", lw=0.6, ls=(0, (2, 2)))
d.set_yscale("log")
d.set_ylim(0.008, 0.7)
d.set_yticks([0.01, 0.05, 0.2, 0.5], ["0.01", "0.05", "0.2", "0.5"])
d.minorticks_off()
d.set_xlim(-0.2, 1.2)
d.set_xticks([0, 1], ["14\nbiopsies", "11\npatients"])
d.set_ylabel("Exact p", labelpad=2)
F.rec("B", pd.DataFrame([(k, *v) for k, v in I.items()], columns=["readout", "p_biopsies", "p_patients"]))
# C the healing difference under other analyses
IN = lambda q: pd.read_csv(q).replace(
    {
        "readout": {
            "Programme mean": "M",
            "Fibroblast mean": "M",
            "High-state fraction": "W",
            "Fibroblast composition": "F",
            "Fibroblast fraction": "F",
        }
    }
)
om, one, eq = (
    IN(RES / "healing_leave_one_out.csv"),
    IN(RES / "healing_one_biopsy.csv"),
    IN(RES / "healing_100_cells.csv"),
)
a1 = pd.read_csv(RES / "matched_depth_contrasts.csv").query("contrast=='healed_vs_not' and rule=='matched'")
ds = (
    pd.read_csv(RES / "depth_stratified_contrasts.csv")
    .query("contrast=='healed_vs_not'")
    .set_index("readout")
)
a3 = pd.read_csv(RES / "unseen_people_contrasts.csv").query("contrast=='healed_vs_not'")
x = pd.read_csv(RES / "capacity_refits.csv").query("fit!='frozen'")
A6 = pd.read_csv(RES / "refit_contrasts.csv")
u = t[t.g.isin(["DFU-H", "DFU-NH"])]
di = lambda z, c: z[c][z.g.eq("DFU-H")].mean() - z[c][z.g.eq("DFU-NH")].mean()
out = []
ROW = [
    "11 patients, primary",
    "14 biopsies",
    "Equal biopsies",
    "One biopsy each",
    "One patient omitted",
    "100 cells each",
    "Matched depth",
    "Depth strata",
    "Unseen people",
    "26 refits",
]
for j, (r, sc) in enumerate((("M", "M"), ("W", "W"), ("F", "fibroblast"))):
    c = F.ax(
        2.98 + 0.84 * j,
        Y2,
        0.74,
        H2,
        "Healed minus non-healed" if j == 0 else None,
        "C" if j == 0 else None,
        lx=2.0,
    )
    pr = prim.loc[("healed_vs_not", r)]
    lo, hi = json.loads(pr.diff_ci)
    V = {
        0: [pr["diff"]],
        1: [di(u, sc)],
        2: [di(u.groupby(["p", "g"])[sc].mean().reset_index(), sc)],
        3: one.difference[one.readout.eq(r)].tolist(),
        4: om.difference[om.readout.eq(r)].tolist(),
    }
    if r != "F":
        V |= {
            5: eq.difference[eq.readout.eq(r)].tolist(),
            6: a1["diff"][a1.readout.eq(r)].tolist(),
            7: [ds["diff"][r]],
            8: a3["diff"][a3.readout.eq(r) & a3.seed.ne("mean of 3")].tolist(),
            9: x[f"{r}_diff"].tolist() + A6[f"heal_{r}"].tolist(),
        }
        assert len(V[9]) == 26 and len(V[6]) == 3 and len(V[8]) == 3 and len(V[5]) == 250
    assert len(V[3]) == 8 and len(V[4]) == 11
    c.axvspan(lo, hi, color="#EDF1F6", lw=0, zorder=0)
    c.axvline(0, color="black", lw=0.6)
    c.plot([lo, hi], [0, 0], color=CHECK, lw=1.6)
    for k_ in ((7, ds.diff_ci.get(r)), (8, a3.set_index(["seed", "readout"]).diff_ci.get(("mean of 3", r)))):
        if r != "F":
            l_, h_ = json.loads(k_[1])
            c.plot([l_, h_], [k_[0]] * 2, color="#9DB4CC", lw=1)
    for k_, v in V.items():
        v = np.asarray(v, float)
        c.scatter(
            v,
            k_ + (swarm(v, 0.3, 0.03) if 1 < len(v) < 40 else jit(len(v), 0.28, 3) if len(v) > 40 else 0),
            s=26 if k_ == 0 else 15 if len(v) == 1 else 9 if len(v) < 40 else 1.6,
            color=CHECK if k_ == 0 else CELL if k_ == 1 else "#4E93BF",
            marker="s" if k_ == 1 else "o",
            lw=0,
            zorder=4,
        )
        out += [dict(readout=r, analysis=ROW[k_], difference=z) for z in v]
    if r == "F":
        c.text(
            0.5,
            7,
            "All intervals\ncross zero",
            ha="center",
            va="center",
            transform=c.get_yaxis_transform(),
            bbox=dict(fc="#EDF1F6", ec="none", pad=0.8),
        )
    c.set_ylim(9.6, -0.6)
    c.set_yticks(range(10), ROW if j == 0 else [])
    c.tick_params(axis="y", length=0)
    c.set_xlim(*{"M": (-0.1, 0.24), "W": (-0.2, 0.44), "F": (-0.13, 0.29)}[r])
    c.set_xticks([0, 0.2])
    c.set_xlabel(r)
F.rec("C", out)
# D search
x1 = pd.read_csv(RES / "topic_search_ratios_patients.csv")
x1 = x1[x1.readout.eq("S")].max_ratio
x2 = pd.read_csv(RES / "topic_search_ratios_all_cells.csv").drop(columns="allocation").max(axis=1)
cal = pd.read_csv(RES / "topic_search.csv").query("cell_set=='all cells'").set_index("rule")
for j, (v, k, l, cc) in enumerate(
    ((x2, "cell-weighted", "Cells equal", "#7B3F98"), (x1, "patient-weighted", "Patients equal", CHECK))
):
    f = F.ax(
        5.86, Y2 + 0.86 * j, 0.96, 0.76, "Topic search" if j == 0 else None, "D" if j == 0 else None, lx=5.48
    )
    ob = cal.topic0_observed_ratio[k]
    b = np.arange(1, 8.01, 0.2)
    n, _ = np.histogram(v, b)
    hit = b[:-1] + 0.1 >= ob
    f.bar(b[:-1], n, 0.19, align="edge", color=np.where(hit, cc, "#D3D7DE"), lw=0)
    f.axvline(ob, color="black", lw=1)
    sh = (v >= ob - 1e-12).mean()
    assert abs(sh - cal.max_calibrated_p_topic0[k]) < 1e-9
    f.text(
        1.02,
        0.97,
        f"{l}\n{100 * sh:.1f}% reach\n{ob:.2f}",
        transform=f.transAxes,
        ha="right",
        va="top",
        fontsize=6.6,
        linespacing=1.1,
    )
    f.set_xlim(1, 7.5)
    f.set_ylabel("Relabellings", fontsize=6.6, labelpad=1)
    f.set_xticks([1, 3, 5, 7], ["1", "3", "5", "7"] if j else [])
f.set_xlabel("Largest ratio")
F.rec("D", pd.DataFrame(dict(patient_weighted=x1.to_numpy(), cell_weighted=x2.to_numpy())))
# E ulcer AUC under other analyses, other models and for the marker cluster
Y3 = 4.72
H3 = 2.46
A1 = pd.read_csv(RES / "matched_depth_contrasts.csv").query("readout=='M'")
A3 = pd.read_csv(RES / "unseen_people_contrasts.csv").query("readout=='M'")
WF = pd.read_csv(RES / "unseen_people_within_fold.csv").groupby("seed")[["auc_all", "auc_dm"]].mean()
DS = pd.read_csv(RES / "depth_stratified_contrasts.csv").query("readout=='M'").set_index("contrast")
OM = pd.read_csv(RES / "other_models.csv")
RC, RP = pd.read_csv(RES / "cluster_settings.csv"), pd.read_csv(RES / "cluster_repeats.csv")
K = [("ulcer_vs_15_intact", CHECK, -0.17), ("ulcer_vs_6_diabetic", DM, 0.17)]
P = pd.read_csv(RES / "primary_contrasts.csv").query("readout=='M'").set_index("contrast")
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
rows.append(("Unseen people", [A3.auc[A3.contrast.eq(k) & A3.seed.ne("mean of 3")].tolist() for k, *_ in K]))
rows.append(("Within folds", [WF.auc_all.tolist(), WF.auc_dm.tolist()]))
for l, r in (
    ("New seeds", "base"),
    ("Count loss", "multinomial"),
    ("KL 0.001", "kl0.001"),
    ("KL 0.1", "kl0.1"),
):
    q = A6[A6.variant.eq(r)]
    rows.append((l, [q.auc15.tolist(), q.auc6.tolist()]))
for l, r in (("LDA", "lda"), ("NMF", "nmf")):
    q = OM[OM.model.eq(r)]
    rows.append((l, [q.ulcer_15_auc.tolist(), q.ulcer_6_auc.tolist()]))
rows.append(
    (
        "Marker cluster",
        [RC.ulcer_auc15.tolist() + RP.ulcer_auc15.tolist(), RC.ulcer_auc6.tolist() + RP.ulcer_auc6.tolist()],
    )
)
e = F.ax(1.0, Y3, 1.36, H3, None, "E", lx=0.02)
e.set_title("Ulcer AUC", loc="left", x=0)
rc = []
for i, (l, vv) in enumerate(rows):
    assert all(len(v) for v in vv), l
    yy = i + (0.5 if l == "Marker cluster" else 0.25 if l in ("LDA", "NMF") else 0)
    for (k, cc, dy), v in zip(K, vv):
        e.plot([0.5, np.mean(v)], [yy + dy] * 2, color=cc, lw=0.8, alpha=0.35)
        e.scatter(
            v,
            [yy + dy] * len(v),
            s=11 if len(v) < 10 else 7,
            color=cc,
            lw=0,
            zorder=3,
            alpha=1 if len(v) < 10 else 0.5,
        )
        rc += [dict(run=l, contrast=k, auc=z) for z in v]
e.axvline(0.5, color="black", lw=0.6)
e.set_xlim(0.48, 0.92)
e.spines["left"].set_visible(False)
yt = [
    i + (0.5 if r[0] == "Marker cluster" else 0.25 if r[0] in ("LDA", "NMF") else 0)
    for i, r in enumerate(rows)
]
e.set_yticks(yt, [r[0] for r in rows])
e.set_ylim(yt[-1] + 0.6, -0.6)
e.tick_params(axis="y", length=0)
e.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
e.set_xlabel("AUC against intact donors")
e.legend(
    handles=[
        Line2D([], [], marker="o", ls="", ms=3.8, color=k, mew=0, label=l)
        for k, l in ((CHECK, "All 15"), (DM, "6 diabetic"))
    ],
    loc="lower right",
    ncol=2,
    columnspacing=0.4,
    bbox_to_anchor=(1.13, 0.985),
    handletextpad=0.05,
)
F.rec("E", rc)
# F all 15 topics on both contrasts
B6 = pd.read_csv(RES / "all_topics.csv").query("cells=='fibroblasts'")
LM = pd.read_csv(RES / "all_topics_limits.csv").set_index(["cells", "contrast"]).limit95
h_ = B6[B6.contrast.eq("healed v non-healed")].set_index("topic").auc
u_ = B6[B6.contrast.eq("ulcer v 15 intact")].set_index("topic").auc
lu = LM[("fibroblasts", "ulcer v 15 intact")]
g = F.ax(3.08, Y3, 1.5, 1.0, "All 15 topics", "F", lx=2.62)
g.axhspan(0.5 - lu, 0.5 + lu, color="#EDF1F6", lw=0)
g.axhline(0.5, color="black", lw=0.5, ls=(0, (2, 2)))
g.axvline(0.5, color="black", lw=0.5, ls=(0, (2, 2)))
OFF = {
    0: (5, 1),
    7: (5, 1),
    3: (-5, 2),
    6: (-5, 0),
    10: (-5, 0),
    8: (0, -7),
    9: (-5, 2),
    11: (-5, 4),
    14: (5, 0),
    4: (5, 4),
    2: (5, 0),
    12: (5, 4),
    5: (5, 1),
    1: (-5, 0),
    13: (5, -4),
}
for k in h_.index:
    g.scatter(h_[k], u_[k], s=24 if k == 0 else 13, color=CELL if k == 0 else CHECK, lw=0, zorder=3)
    dx, dy = OFF.get(k, (4, 0))
    g.annotate(
        str(k),
        (h_[k], u_[k]),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="left" if dx > 0 else "right" if dx < 0 else "center",
        va="center",
        fontsize=6,
    )
g.set_xlim(0.0, 1)
g.set_ylim(0, 1)
g.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
g.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
g.set_xlabel("Healing AUC")
g.set_ylabel("Ulcer AUC", labelpad=1)
F.rec("F", B6)
# G size of the marker cluster and the healing difference
c = F.ax(5.3, Y3, 1.52, 1.0, "Marker cluster size", "G", lx=4.82)
c.axhline(0, color="black", lw=0.6)
hit = RP.p_mean.lt(0.05)
c.scatter(RP.cells / 1000, 100 * RP.difference, s=12, color=np.where(hit, NON, "#8FB4D6"), lw=0, zorder=2)
h5 = RC.p_mean.lt(0.05)
c.scatter(
    RC.cells / 1000,
    100 * RC["diff"],
    s=18,
    marker="D",
    color=np.where(h5, NON, CHECK),
    ec="white",
    lw=0.5,
    zorder=3,
)
z = RC[RC.setting.eq("h1_r0.6")].iloc[0]
c.scatter(z.cells / 1000, 100 * z["diff"], s=48, marker="D", fc="none", ec="black", lw=0.8, zorder=4)
c.set_xlim(0, 6.9)
c.set_ylim(-2, 34)
c.set_xlabel("Fibroblasts in cluster (thousands)")
c.set_ylabel("Difference (points)", labelpad=1)
c.legend(
    handles=[
        Line2D([], [], marker="o", ls="", ms=4, color=k, mew=0, label=l)
        for k, l in ((NON, "p < 0.05"), ("#8FB4D6", "p ≥ 0.05"))
    ],
    loc="upper left",
    handletextpad=0.1,
)
F.rec(
    "G",
    pd.concat(
        [
            RC.rename(columns={"diff": "difference"})[["setting", "cells", "difference", "p_mean"]],
            RP.assign(setting=[f"seed {a_}, resolution {b_}" for a_, b_ in zip(RP.seed, RP.resolution)])[
                ["setting", "cells", "difference", "p_mean"]
            ],
        ]
    ),
)
# H repeated biopsies
cc_ = cells()
cc_ = cc_[cc_.celltype.eq("fibroblast")]
rb = []
LIM = {"G7": 0.0553, "G8": 0.0185, "G23": 0.0309, "G4": 0.0445, "G33": 0.0017, "G34": 0.0041}
F.f.text(3.08 / W, 1 - (Y3 + 1.55) / F.h, "Two biopsies of one wound", fontsize=7.8, va="bottom")
F.f.text(2.62 / W, 1 - (Y3 + 1.545) / F.h, "H", fontsize=9.5, va="bottom")
for j, (pp, gg, m) in enumerate(
    ((("G7", "G8"), "DFU-H", 0.2583), (("G23", "G4"), "DFU-H", 0.0096), (("G33", "G34"), "DFU-NH", 0.0042))
):
    k = F.ax(3.08 + 1.29 * j, Y3 + 1.86, 1.14, H3 - 1.86)
    vs = [np.sort(cc_.topic_0[cc_.sample_title.eq(s)].to_numpy()) for s in pp]
    for v, ls, s, x0 in zip(vs, ("-", (0, (3, 1.2))), pp, (0, 0.57)):
        k.step(v, np.arange(1, len(v) + 1) / len(v), color=GC[gg], lw=1.2, ls=ls)
        k.plot(
            [x0, x0 + 0.09],
            [1.32] * 2,
            color=GC[gg],
            lw=1.2,
            ls=ls if ls == "-" else (0, (2, 1)),
            transform=k.transAxes,
            clip_on=False,
        )
        k.text(x0 + 0.115, 1.32, f"{s}, {len(v):,}", transform=k.transAxes, va="center", fontsize=6.2)
        rb.append(dict(specimen=s, fibroblasts=len(v), mean=v.mean(), split_half_limit=LIM[s]))
    assert abs(abs(vs[0].mean() - vs[1].mean()) - m) < 1e-3
    k.text(0, 1.13, f"Means differ by {m:.3f}", transform=k.transAxes, va="center", fontsize=6.2)
    k.set_xscale("log")
    k.set_xlim(0.005, 1)
    k.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    k.minorticks_off()
    k.axvline(CUT, color="black", lw=0.5, ls=(0, (2, 2)), zorder=0)
    k.set_ylim(0, 1.03)
    k.set_yticks([0, 0.5, 1], ["0", "0.5", "1"] if j == 0 else [])
    if j == 0:
        k.set_ylabel("Share of cells", labelpad=1)
    if j == 1:
        k.set_xlabel("Fibroblast loading")
F.rec("H", rb)
F.save()
