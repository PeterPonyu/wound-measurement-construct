from style import *

F = Fig(5, 7.62)
t = pd.read_csv(RES / "specimens.csv")
pe = pd.read_csv(RES / "people_readouts.csv")
u = pe[pe.group.isin(["DFU-H", "DFU-NH"])]
pc = pd.read_csv(RES / "primary_contrasts.csv")
t1c = pd.read_csv(RES / "composition_contrasts.csv")
prim = pd.concat([pc, t1c])
prim = prim[prim.contrast.eq("healed_vs_not")].set_index("readout")
wc = "W_0.1843"
REC = []
# A-C patients
for j, (k, col, sc, ttl, yl) in enumerate(
    (
        ("A", "M", "M", "Fibroblast mean", "M"),
        ("B", wc, "W", "Above-cut fraction", "W"),
        ("C", "F", "fibroblast", "Composition", "F"),
    )
):
    a = F.ax(0.5 + 1.42 * j, 0.3, 1.0, 1.5, ttl, k, lx=0.02 + 1.44 * j)
    for i, g in enumerate(("DFU-H", "DFU-NH")):
        q = u[u.group.eq(g)].sort_values(col).reset_index(drop=True)
        xx = i + swarm(q[col], 0.26, 0.07)
        for x0, r in zip(xx, q.itertuples()):
            s = t[t.p.eq(r.patient_id)]
            if len(s) > 1:
                for sg, v in zip((-1, 1), s[sc]):
                    a.plot(
                        [x0, x0 + 0.2 * sg],
                        [getattr(r, col) if col != wc else q[wc][r.Index], v],
                        color=GC[g],
                        lw=0.7,
                    )
                    a.scatter(x0 + 0.2 * sg, v, s=13, fc="white", ec=GC[g], lw=0.8, zorder=4)
        a.scatter(xx, q[col], s=24, color=GC[g], lw=0, zorder=5)
        a.plot([i - 0.4, i + 0.4], [q[col].mean()] * 2, color="black", lw=1.3, zorder=3)
        REC.append(q[["patient_id", "group", "n_fib"]].assign(readout=yl, value=q[col]))
    a.set_xticks([0, 1], ["Healed", "Non-healed"])
    a.set_xlim(-0.6, 1.6)
    a.set_ylabel(yl)
    a.set_ylim(0, None)
    key = {"M": "M", "W": "W", "F": "F"}[yl]
    a.text(1.0, 1.0, f"p = {prim.p_mean[key]:.3f}", transform=a.transAxes, ha="right", va="top")
F.rec("A-C", pd.concat(REC))
# D unit of analysis
e5 = pd.read_csv(RES / "published_marker_contrasts.csv")
d = F.ax(4.98, 0.3, 0.86, 1.5, "Unit of analysis", "D", lx=4.5)
I = {"M": (0.0894, 0.3121), "W": (0.1199, 0.3697), "F": (0.2697, 0.4697)}
q = e5.set_index(["contrast", "readout"]).p_exact_mean_difference
for r in ("R1", "R2", "R3"):
    I[r] = tuple(q[(f"healed vs non-healed {w}", r)] for w in ("specimens (9 vs 5)", "patients (7 vs 4)"))
assert abs(q[("healed vs non-healed specimens (9 vs 5)", "M")] - I["M"][0]) < 1e-3
for k, (p1, p2) in I.items():
    cc = CHECK if k in "MWF" else "#D08A1D"
    d.plot([0, 1], [p1, p2], color=cc, lw=1.1, marker="o", ms=3.8, mec="white", mew=0.4)
for k, l in (("F", "F"), ("W", "W"), ("M", "M"), ("R2", "Markers")):
    d.text(1.09, I[k][1] * {"F": 1.12, "M": 0.86}.get(k, 1), l, va="center")
d.axhline(0.05, color="black", lw=0.6, ls=(0, (2, 2)))
d.set_yscale("log")
d.set_ylim(0.008, 0.7)
d.set_yticks([0.01, 0.05, 0.2, 0.5], ["0.01", "0.05", "0.2", "0.5"])
d.minorticks_off()
d.set_xlim(-0.2, 1.2)
d.set_xticks([0, 1], ["14\nbiopsies", "11\npatients"])
d.set_ylabel("Exact p", labelpad=4)
F.rec("D", pd.DataFrame([(k, *v) for k, v in I.items()], columns=["readout", "p_biopsies", "p_patients"]))
# E contrasts
H = pd.read_csv(RES / "healing_leave_one_out.csv").replace(
    {"readout": {"Fibroblast composition": "Fibroblast fraction"}}
)
FF = pd.read_csv(RES / "healing_one_biopsy.csv")
EE = pd.read_csv(RES / "healing_100_cells.csv")
FF, EE = (z.replace({"readout": {"Programme mean": "Fibroblast mean"}}) for z in (FF, EE))
e = F.ax(0.5, 2.3, 2.62, 1.5, "Patient contrasts", "E", lx=0.02)
nm = {"M": "Fibroblast mean", "W": "High-state fraction", "F": "Fibroblast fraction"}
bi = {"M": 0.1335, "W": 0.2380, "F": 0.0888}
for i, k in enumerate("MWF"):
    lo, hi = json.loads(prim.diff_ci[k])
    e.plot([lo, hi], [i - 0.3] * 2, color=CHECK, lw=1.6)
    e.scatter(prim["diff"][k], i - 0.3, s=26, color=CHECK, lw=0, zorder=4)
    v = H.difference[H.readout.eq(nm[k])]
    assert len(v) == 11, (k, H.readout.unique())
    e.scatter(v, i - 0.06 + jit(len(v), 0.045, i), s=7, color=NON, lw=0)
    v = FF.difference[FF.readout.eq(nm[k])]
    e.scatter(v, i + 0.13 + jit(len(v), 0.03, i), s=9, marker="D", color="#7B3F98", lw=0)
    v = EE.difference[EE.readout.eq(nm[k])]
    e.scatter(v, i + 0.3 + jit(len(v), 0.05, i), s=1.6, color="#58B3A4", lw=0, alpha=0.7)
    e.scatter(bi[k], i - 0.3, s=20, marker="s", fc="white", ec=CELL, lw=1, zorder=5)
e.text(0.86, 2.5, "All intervals cross zero", ha="right", va="bottom")
e.axvline(0, color="black", lw=0.6)
e.set_yticks(range(3), list("MWF"))
e.set_ylim(2.55, -0.6)
e.tick_params(axis="y", length=0)
e.set_xlabel("Healed minus non-healed")
e.set_xlim(-0.17, 0.86)
e.set_xticks([0, 0.2, 0.4])
e.legend(
    handles=[
        plt.Line2D([], [], marker="o", lw=1.6, ms=4.6, color=CHECK, mew=0, label="Patients, 95% interval"),
        plt.Line2D([], [], marker="s", ls="", ms=4, mfc="white", mec=CELL, label="14 biopsies"),
        plt.Line2D([], [], marker="o", ls="", ms=2.8, color=NON, mew=0, label="One patient omitted"),
        plt.Line2D([], [], marker="D", ls="", ms=2.8, color="#7B3F98", mew=0, label="One biopsy each"),
        plt.Line2D([], [], marker="o", ls="", ms=2, color="#58B3A4", mew=0, label="100 cells each"),
    ],
    loc="upper right",
    bbox_to_anchor=(1.02, 1.03),
)
F.rec(
    "E",
    pd.concat(
        [
            H.assign(kind="one patient omitted"),
            FF.assign(kind="one biopsy each"),
            EE.assign(kind="100 cells each"),
        ]
    )[["kind", "readout", "difference", "exact_p"]],
)
# F every topic
B6 = pd.read_csv(RES / "all_topics.csv").query("contrast=='healed v non-healed'")
g_ = F.ax(3.72, 2.3, 0.98, 1.5, "All 15 topics", "F", lx=3.36)
fbq = B6[B6.cells.eq("fibroblasts")].set_index("topic")
alq = B6[B6.cells.eq("all cells")].set_index("topic")
od = fbq.auc.sort_values(ascending=False).index
lim = (
    pd.read_csv(RES / "all_topics_limits.csv")
    .set_index(["cells", "contrast"])
    .limit95[("fibroblasts", "healed v non-healed")]
)
g_.axvspan(0.5 - lim, 0.5 + lim, color="#EDF1F6", lw=0)
g_.axvline(0.5, color="black", lw=0.6)
for i, k in enumerate(od):
    g_.plot([fbq.auc[k], alq.auc[k]], [i, i], color="#D3D7DE", lw=1.2, zorder=1)
    g_.scatter(alq.auc[k], i, s=11, color="#E9A24B", lw=0, zorder=2)
    g_.scatter(fbq.auc[k], i, s=15, color=CHECK, lw=0, zorder=3)
g_.set_yticks(range(15), [str(k) for k in od], fontsize=6)
g_.set_ylim(14.7, -0.7)
g_.set_xlim(0, 1)
g_.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
g_.tick_params(axis="y", length=0)
g_.set_xlabel("Healed v non-healed AUC")
g_.set_ylabel("Topic", labelpad=1)
F.rec("F", B6)
# G search
x1 = pd.read_csv(RES / "topic_search_ratios_patients.csv")
x1 = x1[x1.readout.eq("S")].max_ratio
x2 = pd.read_csv(RES / "topic_search_ratios_all_cells.csv").drop(columns="allocation").max(axis=1)
cal = pd.read_csv(RES / "topic_search.csv").query("cell_set=='all cells'").set_index("rule")
for j, (v, k, l, cc) in enumerate(
    ((x1, "patient-weighted", "Patient weighting", CHECK), (x2, "cell-weighted", "Cell weighting", "#7B3F98"))
):
    f = F.ax(
        5.3, 2.3 + 0.83 * j, 1.5, 0.67, "Topic search" if j == 0 else None, "G" if j == 0 else None, lx=4.86
    )
    ob = cal.topic0_observed_ratio[k]
    b = np.arange(1, 8.01, 0.2)
    n, _ = np.histogram(v, b)
    hit = b[:-1] + 0.1 >= ob
    f.bar(b[:-1], n, 0.19, align="edge", color=np.where(hit, cc, "#D3D7DE"), lw=0)
    f.axvline(ob, color="black", lw=1)
    sh = (v >= ob - 1e-12).mean()
    assert abs(sh - cal.max_calibrated_p_topic0[k]) < 1e-9
    f.text(1, 0.95, f"{l}\n{100 * sh:.1f}% reach {ob:.2f}", transform=f.transAxes, ha="right", va="top")
    f.set_xlim(1, 7.5)
    f.set_ylabel("Labelings")
    f.set_ylabel("Relabellings", fontsize=6.6)
    if j == 0:
        f.set_xticklabels([])
f.set_xlabel("Largest healed / non-healed ratio")
F.rec("G", pd.DataFrame(dict(patient_weighted=x1.to_numpy(), cell_weighted=x2.to_numpy())))
# G repeated biopsies
c = cells()
c = c[c.celltype.eq("fibroblast")]
rb = []
for j, (p, g, m) in enumerate(
    ((("G7", "G8"), "DFU-H", 0.2583), (("G23", "G4"), "DFU-H", 0.0096), (("G33", "G34"), "DFU-NH", 0.0042))
):
    k = F.ax(
        0.5 + 1.12 * j,
        4.42,
        0.95,
        1.2,
        "Repeated biopsies" if j == 0 else None,
        "H" if j == 0 else None,
        lx=0.02,
    )
    vs = [np.sort(c.topic_0[c.sample_title.eq(s)].to_numpy()) for s in p]
    for v, ls, s in zip(vs, ("-", (0, (3, 1.2))), p):
        k.step(v, np.arange(1, len(v) + 1) / len(v), color=GC[g], lw=1.2, ls=ls, label=f"{s}, {len(v):,}")
        rb.append(dict(specimen=s, fibroblasts=len(v), mean=v.mean()))
    assert abs(abs(vs[0].mean() - vs[1].mean()) - m) < 1e-3
    k.set_xscale("log")
    k.set_xlim(0.005, 1)
    k.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    k.minorticks_off()
    k.axvline(CUT, color="black", lw=0.5, ls=(0, (2, 2)), zorder=0)
    k.set_ylim(0, 1.02)
    k.set_yticks([0, 0.5, 1])
    k.legend(
        loc="lower right",
        fontsize=6.4,
        handlelength=1.3,
        bbox_to_anchor=(1.1, 0),
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.85,
        borderpad=0.1,
    )
    if j:
        k.set_yticklabels([])
    else:
        k.set_ylabel("Cumulative share")
    if j == 1:
        k.set_xlabel("Topic 0 loading")
F.rec("H", rb)
# H, I reclustering
m = pd.read_parquet(RES / "fibroblast_umap.parquet")
r = np.random.default_rng(2).permutation(len(m))
hit = m.cluster.eq(5)
assert hit.sum() == 1916
h = F.ax(3.92, 4.35, 1.44, 1.42, "Fibroblast clusters", "I", lx=3.72)
pal = dict(
    zip(
        range(14),
        [
            "#D5DEE8",
            "#C4D3E0",
            "#E3E0D3",
            "#D9D3E3",
            "#CFE1DA",
            "#D9594C",
            "#E9DCCB",
            "#C9CFDA",
            "#DDE6D8",
            "#E6D3DB",
            "#D0DADF",
            "#E2E2E8",
            "#D8E0CC",
            "#CDD0E3",
        ],
    )
)
h.scatter(m.x.iloc[r], m.y.iloc[r], s=0.5, c=m.cluster.iloc[r].map(pal), lw=0, rasterized=True)
h.axis("off")
i_ = F.ax(5.42, 4.35, 1.44, 1.42, "Topic 0 loading")
o = np.argsort(m.topic_0.to_numpy())
cm = mpl.colors.LinearSegmentedColormap.from_list(
    "t", ["#E4E6EA", "#F3C98B", "#DE6E4B", "#8E2A5B", "#3A1650"]
)
s = i_.scatter(
    m.x.iloc[o], m.y.iloc[o], s=0.5, c=m.topic_0.iloc[o], cmap=cm, vmin=0, vmax=0.8, lw=0, rasterized=True
)
i_.axis("off")
cb = F.ax(6.05, 5.72, 0.7, 0.05)
F.f.colorbar(s, cax=cb, orientation="horizontal", ticks=[0, 0.4, 0.8])
cb.tick_params(length=1.5)
z = m[hit]
h.annotate(
    "Marker cluster",
    (z.x.median(), z.y.median()),
    xytext=(0.02, -0.03),
    textcoords="axes fraction",
    arrowprops=dict(arrowstyle="-", lw=0.5),
    va="center",
)
# I cluster markers
mk = pd.read_csv(RES / "clusters.csv", index_col=0)
G = ["MMP1", "MMP3", "MMP11", "HIF1A", "CHI3L1", "TNFAIP6"]
o = mk.mean_z.sort_values(ascending=False).index
zz = (mk[G] / mk[G].max()).loc[o]
p = F.ax(0.62, 6.12, 1.32, 1.12, "Published markers", "J", lx=0.02)
im = p.imshow(
    zz.T,
    aspect="auto",
    cmap=mpl.colors.LinearSegmentedColormap.from_list("m", ["#F1F3F6", "#F0B08A", "#D9594C", "#7E1F33"]),
    vmin=0,
    vmax=1,
)
p.set_yticks(range(6), G)
p.set_xticks([0, 6.5, 13], ["1", "Clusters", "14"])
p.tick_params(length=0)
[p.spines[q].set_visible(False) for q in p.spines]
p.add_patch(Rectangle((-0.5, -0.5), 1, 6, fill=False, ec="black", lw=1, clip_on=False))
cb = F.ax(1.98, 6.32, 0.05, 0.7)
F.f.colorbar(im, cax=cb, ticks=[0, 1])
cb.tick_params(length=1.5)
F.rec("J", mk.loc[o].reset_index(names="cluster"))
# J abundance
ap = pd.read_csv(RES / "cluster_people.csv")
q = F.ax(2.7, 6.12, 1.42, 1.12, "Cluster abundance", "K", lx=2.28)
for i, g in enumerate(GC):
    v = ap.F[ap.group.eq(g)].to_numpy()
    q.scatter(i + swarm(v, 0.3, 0.06), 100 * v, s=16, color=GC[g], lw=0)
    q.plot([i - 0.36, i + 0.36], [100 * v.mean()] * 2, color="black", lw=1.2)
q.set_xticks(range(4), ["Healed", "Non-\nhealed", "Diab.\nintact", "Non-d.\nintact"], fontsize=6.5)
q.set_ylabel("Fibroblasts (%)")
F.rec("K", ap)
# K settings
R = pd.read_csv(RES / "cluster_settings.csv")
k = F.ax(5.18, 6.12, 1.22, 1.12, "Clustering settings", "L", lx=4.32)
for i, r in R.iterrows():
    lo, hi = json.loads(r.ci)
    cc = CHECK if r.setting.startswith("h1") else "#9CC3E3"
    k.plot([100 * lo, 100 * hi], [i] * 2, color=cc, lw=1.2)
    k.scatter(
        100 * r["diff"],
        i,
        s=20 if r.setting == "h1_r0.6" else 9,
        color=cc,
        lw=0,
        zorder=3,
        marker="D" if r.setting == "h1_r0.6" else "o",
    )
    k.text(1.04, i, f"{r.p_mean:.3f}", transform=k.get_yaxis_transform(), va="center", fontsize=6.4)
k.axvline(0, color="black", lw=0.6)
k.set_yticks(
    range(12),
    [
        ("Integrated " if i == 0 else "Not integr. " if i == 6 else "") + s.split("_r")[1]
        for i, s in enumerate(R.setting)
    ],
    fontsize=6.4,
)
k.set_ylim(11.6, -0.6)
k.tick_params(axis="y", length=0)
k.set_xlabel("Healed minus non-healed (points)")
k.text(1.04, -1.1, "p", transform=k.get_yaxis_transform(), fontsize=6.6)
F.rec("L", R)
F.save()
