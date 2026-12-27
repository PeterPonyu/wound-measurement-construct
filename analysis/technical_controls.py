"""Technical controls of the fibroblast score in the 25 discovery specimens.

Usage: technical_controls.py cells | thinning
cells: marker_dots, matched_counts (equal panel counts per fibroblast), transcript_exclusion (fibroblasts without
immune transcripts, and shares adjusted for other cells), covariates, melanocyte_attribution, published_marker_curve.
thinning: thinning_transitions and thinning_healing (quality control, gate and projection of thinned counts).
"""

from common import *
from scipy.stats import spearmanr

C0 = 0.184  # rounded cut of the depth and transcript controls
GENES = "COL1A1 PDGFRA KRT14 KRT10 LYZ CD3D MS4A1 PECAM1 CCL21 RGS5 TPSAB1 PMEL DCD TIMP1 CHI3L1 FN1 DCN LUM".split()
NAMES = dict(
    b_plasma="B/plasma", endothelial="Blood EC", fibroblast="Fibro.", keratinocyte="Keratin.", lymphatic_ec="Lymph EC",
    mast="Mast", melanocyte="Melano.", myeloid="Myeloid", pericyte_smc="Mural", sweat_gland="Gland", t_cell="T cell",
)  # fmt: skip
IMMUNE = "PTPRC LYZ CD68 CD163 AIF1 TYROBP FCER1G CD3D CD3E MS4A1 CD79A MZB1 JCHAIN IGKC".split()
DISSOCIATION = (
    "FOS FOSB JUN JUNB JUND EGR1 ATF3 HSPA1A HSPA1B HSP90AA1 HSP90AB1 DNAJA1 DNAJB1 DNAJB4 HSPH1 HSPB1 SOCS3 ZFP36 "
    "IER2 IER3 DUSP1 KLF6 NR4A1 PPP1R15A RHOB CEBPB CEBPD ID1 ID2 MYC BTG1 BTG2 CCN1 HSPE1 HSPD1 UBC"
).split()


def log_expression(X, genes, wanted):
    """log1p of counts per 10,000 for the wanted genes."""
    s = library_normalize(X)[:, pd.Index(genes).get_indexer(wanted)]
    return np.log1p(np.asarray(s.todense(), dtype=np.float32) * 1e4)


def set_score(X, genes, wanted):
    e = log_expression(X, genes, [g for g in wanted if g in set(genes)])
    sd = e.std(0)
    return ((e - e.mean(0)) / np.where(sd == 0, 1, sd)).mean(1)


def marker_dots(c, X, genes):
    raw_, total = (
        X[:, pd.Index(genes).get_indexer(GENES)].toarray().astype(float),
        np.asarray(X.sum(1)).ravel(),
    )
    logs, rows = np.log1p(raw_ / total[:, None] * 1e4), []
    for k, i in c.groupby("celltype").indices.items():
        pooled = np.log1p(raw_[i].sum(0) / total[i].sum() * 1e4)
        for j, g in enumerate(GENES):
            rows.append(
                dict(
                    celltype=NAMES[k],
                    gene=g,
                    cells=len(i),
                    mean_log1p_cp10k=logs[i, j].mean(),
                    detected_fraction=(raw_[i, j] > 0).mean(),
                    pseudobulk_log1p_cp10k=pooled[j],
                )
            )
    d = pd.DataFrame(rows)
    d["scaled"] = d.groupby("gene").mean_log1p_cp10k.transform(lambda v: (v - v.min()) / (v.max() - v.min()))
    d.to_csv(RES / "marker_dots.csv", index=False)


def matched_counts(c, X, genes, model):
    """Every fibroblast reduced to the lower quartile of panel counts, without replacement."""
    P = align_panel(X, genes, PANEL)[0]
    n = np.asarray(P.sum(1)).ravel()
    fib = np.flatnonzero(c.celltype.eq("fibroblast"))
    target = int(np.percentile(n[fib], 25))
    keep = fib[n[fib] >= target]
    T, r = P[keep].astype(np.int64).tocsr(), np.random.default_rng(0)
    for i in range(T.shape[0]):
        a, b = T.indptr[i], T.indptr[i + 1]
        if T.data[a:b].sum() > target:
            T.data[a:b] = r.multivariate_hypergeometric(T.data[a:b].astype(int), target)
    T.eliminate_zeros()
    after = project_panel(T, model, DEV)[0][:, 0]
    d = pd.DataFrame(
        dict(gsm=c.gsm.to_numpy()[keep], before=c.topic_0.to_numpy()[keep] >= C0, after=after >= C0)
    )
    d.groupby("gsm")[["before", "after"]].mean().to_csv(RES / "matched_counts.csv", index=False)


def two_components(v):
    """BIC of one Gaussian minus BIC of two; positive values favour two."""
    from sklearn.mixture import GaussianMixture

    v = np.asarray(v, float).reshape(-1, 1)
    a, b = (GaussianMixture(k, random_state=0).fit(v).bic(v) for k in (1, 2))
    return a - b


def transcript_exclusion(c, X, genes, myeloid):
    from sklearn.linear_model import LinearRegression

    d = c[["gsm", "celltype"]].assign(high=c.topic_0 >= C0, myeloid=set_score(X, genes, myeloid))
    d["immune"] = np.asarray(X[:, pd.Index(genes).get_indexer(IMMUNE)].sum(1)).ravel()
    f = d[d.celltype.eq("fibroblast")]
    pure = (
        f[f.immune.eq(0) & (f.myeloid <= f.myeloid.quantile(0.25))].groupby("gsm").high.agg(["mean", "size"])
    )
    pure = pure[pure["size"] >= 20]
    w = f.groupby("gsm").high.mean()
    share = pd.crosstab(d.gsm, d.celltype, normalize="index")
    share["immune_positive"] = f.immune.gt(0).groupby(f.gsm).mean()
    rows = [("All", two_components(w[pure.index]), len(pure))]
    rows += [("RNA-\nexcluded", two_components(pure["mean"]), len(pure))]
    for name, cols in (
        ("Immune\nresidual", ["b_plasma", "t_cell", "myeloid", "immune_positive"]),
        ("Placebo\nresidual", ["pericyte_smc", "endothelial", "melanocyte", "sweat_gland"]),
    ):
        x = share.loc[w.index, cols].to_numpy()
        rows.append((name, two_components(w - LinearRegression().fit(x, w).predict(x)), len(w)))
    pd.DataFrame(rows, columns=["label", "value", "specimens"]).to_csv(
        RES / "transcript_exclusion.csv", index=False
    )


def association(x, y):
    rho = spearmanr(x, y)[0]
    out = [spearmanr(np.delete(x, i), np.delete(y, i))[0] for i in range(len(x))]
    return rho, min(out), max(out), sum(v * rho < 0 for v in out)


def covariates(c, X, genes):
    """Rank correlation of the above-cut fraction W with 31 measures, in 20 people and in the 11 with ulcers."""
    fib = c.celltype.eq("fibroblast").to_numpy()
    d = c.assign(diss=set_score(X, genes, DISSOCIATION), umi=np.asarray(X.sum(1)).ravel())
    d["ptprc"] = np.asarray(X[:, list(genes).index("PTPRC")].todense()).ravel() > 0
    g = d[fib].groupby("gsm")
    s = pd.DataFrame(
        dict(tech_diss=g.diss.mean(), tech_umi=g.umi.median(), tech_ptprc_pos=g.ptprc.mean(), n=g.size())
    )
    rows = []
    for p, b in d.groupby("patient_id"):
        f = b[b.celltype.eq("fibroblast")]
        r = dict(ulcer=b.group.iloc[0] in ULCER, W=(f.topic_0 > CUT).mean())
        r |= {f"fib_mean_topic_{k}": f[f"topic_{k}"].to_numpy(float).mean() for k in range(1, 15)}
        r |= {f"frac_{k}": b.celltype.eq(k).mean() for k in sorted(d.celltype.unique())}
        r |= dict(n_cells_total=len(b), n_fibroblasts=len(f))
        q = s.loc[sorted(f.gsm.unique())]
        r |= {k: np.average(q[k], weights=q.n) for k in ("tech_diss", "tech_umi", "tech_ptprc_pos")}
        r["meta_g_number"] = (
            b.groupby("gsm").sample_title.first().str.extract(r"^G(\d+)")[0].astype(float).mean()
        )
        rows.append(r)
    t, out = pd.DataFrame(rows), []
    sign = lambda v: "positive" if v > 0 else "negative" if v < 0 else "zero"
    for k in [x for x in t if x not in ("ulcer", "W")]:
        u = t[t.ulcer]
        a, b = (association(q[k].to_numpy(float), q.W.to_numpy()) for q in (u, t))
        n, m = len(u), len(t)
        r = dict(covariate=k, n_patients_total=n, n_x_finite=n, n_y_finite=n, n_pair_finite=n, rho=a[0])
        r |= dict(direction=sign(a[0]), omission_estimable=n, omission_min=a[1], omission_max=a[2])
        r |= dict(omission_n_pair_min=n - 1, omission_n_pair_max=n - 1, omission_sign_changes=a[3])
        r |= dict(original20_rho=b[0], original20_direction=sign(b[0]), original20_n_pair_finite=m)
        r |= dict(
            original20_omission_min=b[1], original20_omission_max=b[2], original20_omission_sign_changes=b[3]
        )
        r["delta_rho_dfu11_minus_original20"] = a[0] - b[0]
        r["direction_comparison"] = "same" if sign(a[0]) == sign(b[0]) else "different"
        out.append(r)
    pd.DataFrame(out).to_csv(RES / "covariates.csv", index=False)


def thinning():
    """Quality control, lineage gate and projection repeated on 10 to 75% of the counts, three seeds each."""
    c, ref, model = discovery_cells(), load_marker_reference(), frozen_model("cpu")
    torch.set_num_threads(os.cpu_count())
    runs = [("baseline", 1.0, -1)]
    runs += [
        (f"p{int(100 * r):03d}_s{s}", r, s)
        for r in (0.1, 0.25, 0.5, 0.75)
        for s in (20260925, 20260926, 20260927)
    ]
    trans, spec = [], []
    for gsm, b in c.groupby("gsm"):
        X, genes = raw(gsm)
        base = None
        for run, rate, seed in runs:
            T = thin_counts(X, rate, seed, gsm)
            keep, _, size, _ = qc_metrics(T, genes)
            lineage, margin, markers = frozen_gate(T, genes, ref)
            t0 = project_panel(align_panel(T, genes, PANEL)[0], model)[0][:, 0].astype(float)
            fib = lineage == "fibroblast"
            if base is None:
                base = keep, lineage, fib, int(size.sum())
            k0, l0, f0, n0 = base
            both, f = k0 & keep, keep & fib
            trans.append(
                dict(
                    run=run,
                    rate=rate,
                    seed=seed,
                    n_raw=len(keep),
                    original_qc=k0.sum(),
                    current_qc=keep.sum(),
                    common_qc=both.sum(),
                    lost_qc=(k0 & ~keep).sum(),
                    gained_qc=(~k0 & keep).sum(),
                    original_fibroblasts=(k0 & f0).sum(),
                    original_fibroblasts_lost_qc=(k0 & f0 & ~keep).sum(),
                    current_fibroblasts=f.sum(),
                    common_qc_lineage_changed=(both & (l0 != lineage)).sum(),
                    common_qc_fibroblast_exit=(both & f0 & ~fib).sum(),
                    common_qc_fibroblast_entry=(both & ~f0 & fib).sum(),
                    current_qc_zero_marker_cells=(keep & (markers == 0)).sum(),
                    current_qc_exact_marker_ties=(keep & (margin == 0)).sum(),
                    current_qc_missing_score=(keep & ~np.isfinite(t0)).sum(),
                    raw_count_total=n0,
                    thinned_count_total=int(size.sum()),
                )
            )
            r = dict(run=run, rate=rate, patient=b.patient_id.iloc[0], group=b.group.iloc[0], n=keep.sum())
            spec.append(r | dict(n_fib=f.sum(), total=t0[f].sum(), high=(t0[f] > CUT).sum()))
        print(gsm, flush=True)
    t = pd.DataFrame(trans).groupby(["run", "rate", "seed"]).sum().reset_index()
    t["original_qc_retention_fraction"] = t.common_qc / t.original_qc
    t["common_qc_lineage_change_fraction"] = t.common_qc_lineage_changed / t.common_qc
    t["realized_count_fraction"] = t.thinned_count_total / t.raw_count_total
    t.to_csv(RES / "thinning_transitions.csv", index=False)
    s = pd.DataFrame(spec)
    s = s[s.group.isin(ULCER)].groupby(["run", "rate", "patient", "group"]).sum().reset_index()
    s["Fibroblast mean"], s["High-state fraction"] = s.total / s.n_fib, s.high / s.n_fib
    s["Composition"] = s.n_fib / s.n
    rows = []
    for (run, rate), b in s.groupby(["run", "rate"]):
        h = b.group.eq("DFU-H").to_numpy()
        for k in ("Fibroblast mean", "High-state fraction", "Composition"):
            v = b[k].to_numpy()
            rows.append(
                dict(rate=rate, readout=k, d=v[h].mean() - v[~h].mean(), p=exact_mean_diff(v[h], v[~h]))
            )
    g = pd.DataFrame(rows).groupby(["rate", "readout"], sort=False)
    o = pd.DataFrame(
        dict(n_runs=g.size(), n_estimable=g.size(), difference_min=g.d.min(), difference_max=g.d.max())
    )
    o["exact_p_min"], o["exact_p_max"] = g.p.min(), g.p.max()
    o = o.reset_index().sort_values("rate", key=lambda v: v.where(v < 1, 0), kind="stable")
    o.to_csv(RES / "thinning_healing.csv", index=False)
    print(t[["run", "original_qc_retention_fraction", "common_qc_lineage_change_fraction"]].to_string())


def from_other_tables():
    """Leading genes of melanocytes, and published marker positivity in windows of 1,000 fibroblasts by loading.

    Reads tables of attribution_profiles.py and published_markers.py.
    """
    a = pd.read_csv(RES / "attribution_by_cell_set.csv", index_col=0).melanocyte
    x = pd.read_csv(RES / "mean_inputs.csv", index_col=0)
    top = a.sort_values(ascending=False).iloc[:12]
    up = x.loc[top.index, "mean_input_melanocyte"] > x.loc[top.index, "baseline_all_cells"]
    strong = set(PANEL[np.argsort(-BETA[0])[:50]])
    d = pd.DataFrame(
        dict(mean_attribution=top, input_above_reference=up, in_decoder_top50=top.index.isin(strong))
    )
    d.rename_axis("gene").to_csv(RES / "melanocyte_attribution.csv")
    c = pd.read_parquet(RES / "published_marker_foot_cells.parquet")
    c = c[c.celltype.eq("fibroblast")].sort_values("topic_0")
    t, pos = c.topic_0.to_numpy(), (c.core >= 2).to_numpy()
    w = [slice(s, s + 1000) for s in range(0, len(c) - 999, 250)]
    d = dict(
        median_topic0_loading=[np.median(t[i]) for i in w],
        module_positive_fraction=[pos[i].mean() for i in w],
    )
    pd.DataFrame(d).to_csv(RES / "published_marker_curve.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "thinning":
        thinning()
        sys.exit()
    cells = discovery_cells()
    counts, names = discovery_counts()
    marker_dots(cells, counts, names)
    matched_counts(cells, counts, names, frozen_model())
    transcript_exclusion(cells, counts, names, load_marker_reference()["markers_by_lineage"]["myeloid"])
    covariates(cells, counts, names)
    from_other_tables()
