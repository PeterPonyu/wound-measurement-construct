"""The score in three other ulcer cohorts: links with lineages, CXCL13 detection and prevalence share.
Usage: other_ulcers.py cells | tables | checks | source"""

import gzip
import re
from concurrent.futures import ProcessPoolExecutor

import h5py
import scipy.io as sio
from common import *
from scipy.stats import binomtest, rankdata

LIN = [
    "b_plasma",
    "endothelial",
    "keratinocyte",
    "lymphatic_ec",
    "mast",
    "melanocyte",
    "myeloid",
    "pericyte_smc",
    "sweat_gland",
    "t_cell",
]
GENES6 = ["CXCL13", "CHI3L1", "CHI3L2", "TIMP1", "MMP1", "IER3"]
TC = ["CD2", "CD3D", "CD3E", "CD3G", "TRAC", "TRBC1", "TRBC2"]
B = 100000
rng = np.random.default_rng(20261227)


def read_h5(f):
    with h5py.File(f, "r") as q:
        m = q["matrix"]
        X = sp.csc_matrix(
            (m["data"][()].astype(np.int32), m["indices"][()], m["indptr"][()]), shape=tuple(m["shape"][()])
        ).T.tocsr()
        n = m["features/name"][()].astype(str)
        k = m["features/feature_type"][()].astype(str) == "Gene Expression"
    return X[:, k], n[k]


def read_mtx(f):
    n = pd.read_csv(str(f).replace("_matrix.mtx", "_features.tsv"), sep="\t", header=None)
    k = (n[2] == "Gene Expression").to_numpy()
    with gzip.open(f) as z:
        X = sp.csr_matrix(sio.mmread(z), dtype=np.int32).T.tocsr()
    return X[:, k], n[1][k].to_numpy(str)


def specimens():
    """Files and people; repeated specimens carry the same number in the sample name."""
    return (
        [
            ("GSE223964", f, "DIAC" + re.search(r"diab(\d+)", f.name)[1])
            for f in sorted((RAW / "GSE223964").glob("GSM*.h5"))
        ]
        + [
            ("GSE245703", f, "Diac" + re.search(r"diac(\d+)", f.name)[1])
            for f in sorted((RAW / "GSE245703").glob("GSM*.h5"))
        ]
        + [
            ("GSE268834", f, f.name.split("_")[2])
            for f in sorted((RAW / "GSE268834/per_gsm").glob("*_matrix.mtx.gz"))
        ]
    )


def diabetes():
    """Diabetes status of every specimen, from the sample annotation of the three series."""
    o = {}
    for c in ("GSE223964", "GSE245703", "GSE268834"):
        with gzip.open(RAW / c / f"{c}_series_matrix.txt.gz", "rt") as z:
            L = [
                l.rstrip("\n").replace('"', "").split("\t")[1:]
                for l in z
                if l.startswith(("!Sample_geo_accession", "!Sample_characteristics_ch1"))
            ]
        o.update(
            {
                i: "non-diabetic" not in x.lower()
                for i, x in zip(L[0], next(l for l in L[1:] if "diabetic" in l[0].lower()))
            }
        )
    return o


def work(a):
    torch.set_num_threads(1)
    cohort, f, person = a
    X, gn = (read_h5 if f.suffix == ".h5" else read_mtx)(f)
    u, inv = np.unique(gn, return_inverse=True)
    if len(u) < len(gn):
        c = X.tocoo()
        X = sp.csr_matrix((c.data, (c.row, inv[c.col])), shape=(X.shape[0], len(u)), dtype=np.int32)
        gn = u
    X.sort_indices()
    keep, *_ = qc_metrics(X, gn)
    Y = X[np.flatnonzero(keep)]
    lab, _, _ = frozen_gate(Y, gn, load_marker_reference())
    fb = np.flatnonzero(lab == "fibroblast")
    P, found = align_panel(Y[fb], gn, PANEL)
    t, ok = project_panel(P, frozen_model("cpu"), "cpu", 1024)
    P = P.tocsc()
    gsm = f.name.split("_")[0]
    d = pd.DataFrame(
        {g: np.asarray(P[:, int(np.flatnonzero(PANEL == g)[0])].todense()).ravel() > 0 for g in GENES6}
    )
    d.insert(0, "loading", t[:, 0])
    d.insert(0, "gsm", gsm)
    d.insert(0, "person", person)
    d.insert(0, "cohort", cohort)
    d["counts"] = np.asarray(Y[fb].sum(1)).ravel()
    one, tc = np.flatnonzero(gn == "CXCL13"), np.flatnonzero(np.isin(gn, TC))
    n13, nt = (np.asarray(Y[:, i].sum(1)).ravel() for i in (one, tc))
    d["n_CXCL13"], d["n_T"] = n13[fb], nt[fb]
    tl = lab == "t_cell"
    return dict(
        cohort=cohort,
        person=person,
        gsm=gsm,
        cells_released=X.shape[0],
        cells=Y.shape[0],
        panel_genes=found,
        T_CXCL13=int(n13[tl].sum()),
        T_T=int(nt[tl].sum()),
        **pd.Series(lab).value_counts().to_dict(),
    ), d[ok]


def standard(v):
    r = rankdata(v, axis=0).astype(float)
    r = r - r.mean(0)
    s = r.std(0)
    return np.divide(r, s, out=np.zeros_like(r), where=s > 0)


def ranks(S, y, cohort):
    R, Y, ix = (
        np.zeros((len(y), S.shape[1])),
        np.zeros(len(y)),
        [np.flatnonzero(cohort == c) for c in pd.unique(cohort)],
    )
    for i in ix:
        R[i] = standard(S[i])
        Y[i] = standard(y[i])
    return R, Y, ix


def link(S, y, cohort):
    """Spearman correlation in each cohort, averaged over people; p by permutation within cohorts, also for the largest over columns."""
    R, Y, ix = ranks(S, y, cohort)
    n = len(y)
    o = R.T @ Y / n
    N = np.empty((B, S.shape[1]))
    for a in range(0, B, 10000):
        P = np.empty((10000, n))
        for i in ix:
            P[:, i] = Y[i][rng.random((10000, len(i))).argsort(1)]
        N[a : a + 10000] = np.abs(P @ R / n)
    return o, (N >= np.abs(o) - 1e-12).mean(0), (N.max(1)[:, None] >= np.abs(o) - 1e-12).mean(0)


def shares(q, den=None):
    return q[LIN].div(q[LIN].sum(1) if den is None else den, axis=0).to_numpy()


if __name__ == "__main__":
    part = sys.argv[1]
    if part == "cells":
        J = sorted(specimens(), key=lambda j: -j[1].stat().st_size)
        with ProcessPoolExecutor(8) as ex:
            o = list(ex.map(work, J))
        s = pd.DataFrame([a for a, _ in o]).fillna(0).sort_values("gsm")
        s.insert(3, "diabetes", s.gsm.map(diabetes()))
        s.to_csv(RES / "other_ulcers_specimens.csv", index=False)
        pd.concat([b for _, b in o], ignore_index=True).sort_values(["gsm"], kind="stable").to_parquet(
            RES / "other_ulcers_fibroblasts.parquet", index=False
        )
        print(len(s), "specimens,", int(s.cells.sum()), "cells")
        sys.exit()
    s = pd.read_csv(RES / "other_ulcers_specimens.csv")
    D = pd.read_parquet(RES / "other_ulcers_fibroblasts.parquet")
    D["above"] = D.loading > CUT
    if part == "tables":
        g = s.groupby(["cohort", "person"])
        f = D.groupby(["cohort", "person"])
        t = g[["cells", "fibroblast"] + LIN].sum()
        t.insert(0, "specimens", g.size())
        t.insert(1, "diabetes", g.diabetes.first())
        t["M"], t["W"], t["median_counts"], t["B_plasma"] = (
            f.loading.mean(),
            f.above.mean(),
            f.counts.median(),
            t.b_plasma / t.cells,
        )
        for x in GENES6:
            t["detected_" + x] = f[x].mean()
        t = t.reset_index()
        t["used"] = t.fibroblast >= 50
        t.to_csv(RES / "other_ulcers_people.csv", index=False)
        q = t[t.used].reset_index(drop=True)
        cohort = q.cohort.to_numpy()
        M = q.M.to_numpy()
        print("people", len(q), "left out", t.person[~t.used].tolist())
        c = foot_cells()
        c = c[c.group.isin(ULCER)]
        n0 = (
            c[~c.celltype.eq("fibroblast")]
            .groupby("patient_id")
            .celltype.value_counts(normalize=True)
            .unstack()
            .fillna(0)[LIN]
        )
        M0 = c[c.celltype.eq("fibroblast")].groupby("patient_id").topic_0.mean().loc[n0.index]
        sets = (
            [("three cohorts", shares(q), M, cohort)]
            + [(k, shares(q)[cohort == k], M[cohort == k], cohort[cohort == k]) for k in pd.unique(cohort)]
            + [
                ("11 discovery ulcers", n0.to_numpy(), M0.to_numpy(), np.zeros(len(M0))),
                (
                    "four cohorts",
                    np.vstack([shares(q), n0.to_numpy()]),
                    np.r_[M, M0],
                    np.r_[cohort, ["GSE165816"] * len(M0)],
                ),
            ]
        )
        r = pd.DataFrame(
            [
                dict(people=nm, n=len(y), lineage=l, rho=a, p=b, p_over_lineages=d)
                for nm, S, y, k in sets
                for l, a, b, d in zip(LIN, *link(S, y, k))
            ]
        )
        r.to_csv(RES / "other_ulcers_lineages.csv", index=False)
        print(r[r.lineage.isin(["b_plasma", "keratinocyte"])].round(4).to_string())
        rows = []
        for x in GENES6:
            a = D.groupby(["cohort", "person", "above"])[x].agg(["mean", "size"]).unstack()
            e = a[a["size"].fillna(0).min(axis=1) >= 20]["mean"]
            d = (e[True] - e[False]).to_numpy()
            u, w = int((d > 0).sum()), int((d < 0).sum())
            o, p, _ = link(q[["detected_" + x]].to_numpy(), q.B_plasma.to_numpy(), cohort)
            rows.append(
                dict(
                    gene=x,
                    cells_above=D[x][D.above].mean(),
                    cells_below=D[x][~D.above].mean(),
                    people=len(e),
                    higher_above=u,
                    lower_above=w,
                    p_sign=binomtest(u, u + w).pvalue,
                    rho_plasma=o[0],
                    p_plasma=p[0],
                )
            )
        r = pd.DataFrame(rows)
        r.to_csv(RES / "other_ulcers_genes.csv", index=False)
        print(r.round(4).to_string())
        rows = []
        for k, z in q.groupby("cohort"):
            v = D[D.cohort.eq(k) & D.person.isin(z.person)]
            lo, hi = v.loading[~v.above].mean(), v.loading[v.above].mean()
            A = (1 - z.W) * lo + z.W * hi
            R = z.M - A
            V = np.var(z.M)
            rows.append(
                dict(
                    cohort=k,
                    people=len(z),
                    prevalence=np.var(A) / V,
                    bins=np.var(R) / V,
                    covariance=2 * np.mean((A - A.mean()) * (R - R.mean())) / V,
                    rho_M_W=z.M.corr(z.W, method="spearman"),
                )
            )
        r = pd.DataFrame(rows)
        r.to_csv(RES / "other_ulcers_prevalence.csv", index=False)
        print(r.round(3).to_string())
    if part == "checks":
        t = pd.read_csv(RES / "other_ulcers_people.csv")
        s["M"] = s.gsm.map(D.groupby("gsm").loading.mean())
        j, k = LIN.index("b_plasma"), LIN.index("keratinocyte")
        q = t[t.used].reset_index(drop=True)
        rows = []
        for nm, z, y, den in (
            ("primary", q, "M", None),
            ("share of all cells", q, "M", "cells"),
            ("above-cut fraction", q, "W", None),
            ("at least 20 fibroblasts", t[t.fibroblast >= 20], "M", None),
            ("at least 100 fibroblasts", t[t.fibroblast >= 100], "M", None),
            ("at least 300 fibroblasts", t[t.fibroblast >= 300], "M", None),
            ("specimens as units", s[s.fibroblast >= 50], "M", None),
            ("patients with diabetes", q[q.diabetes], "M", None),
        ):
            o, p, m = link(shares(z, None if den is None else z[den]), z[y].to_numpy(), z.cohort.to_numpy())
            rows.append(
                dict(
                    variant=nm,
                    n=len(z),
                    plasma=o[j],
                    plasma_p=p[j],
                    plasma_p_over_lineages=m[j],
                    keratinocyte=o[k],
                    keratinocyte_p=p[k],
                    keratinocyte_p_over_lineages=m[k],
                )
            )
        for i in range(len(q)):
            z = q.drop(index=i)
            R, Y, _ = ranks(shares(z), z.M.to_numpy(), z.cohort.to_numpy())
            o = R.T @ Y / len(z)
            rows.append(dict(variant=f"without {q.person[i]}", n=len(z), plasma=o[j], keratinocyte=o[k]))
        o, p, _ = link(q[["median_counts"]].to_numpy(), q.M.to_numpy(), q.cohort.to_numpy())
        rows.append(dict(variant="fibroblast depth", n=len(q), depth=o[0], depth_p=p[0]))
        r = pd.DataFrame(rows)
        r.to_csv(RES / "other_ulcers_variants.csv", index=False)
        print(r.round(3).to_string())
    if part == "source":
        """Does CXCL13 in fibroblasts come from T cells? Expected carry-over = T-cell transcripts per fibroblast x CXCL13 per T-cell transcript in T cells; then detection without fibroblasts that hold any T-cell transcript."""
        c = foot_cells()
        c = c[c.group.isin(ULCER) & c.celltype.isin(["fibroblast", "t_cell"])]
        X, k = panel_counts(c)
        X = X.tocsc()
        col = lambda g: np.asarray(X[:, np.flatnonzero(np.isin(PANEL, g))].sum(1)).ravel()
        k = k.assign(n_CXCL13=col(["CXCL13"]), n_T=col(TC))
        f0 = k[k.celltype.eq("fibroblast")]
        t0 = k[k.celltype.eq("t_cell")]
        pl = pd.read_csv(RES / "composition_people.csv").set_index("patient_id").B_plasma
        t = pd.read_csv(RES / "other_ulcers_people.csv")
        q = t[t.used].set_index("person")
        V = D[D.person.isin(q.index)]
        S0 = s[s.person.isin(q.index)]
        A = pd.concat(
            [
                pd.DataFrame(
                    dict(
                        cohort="GSE165816",
                        person=f0.patient_id,
                        above=f0.topic_0 > CUT,
                        n_CXCL13=f0.n_CXCL13,
                        n_T=f0.n_T,
                    )
                ),
                V[["cohort", "person", "above", "n_CXCL13", "n_T"]],
            ],
            ignore_index=True,
        )
        Tc = {
            "GSE165816": (t0.n_CXCL13.sum(), t0.n_T.sum()),
            **{c0: (z.T_CXCL13.sum(), z.T_T.sum()) for c0, z in S0.groupby("cohort")},
        }
        share = pd.concat([pl, q.B_plasma])
        rows = []
        for nm, cs in [(c0, [c0]) for c0 in Tc] + [
            ("three cohorts", list(Tc)[1:]),
            ("four cohorts", list(Tc)),
        ]:
            z = A[A.cohort.isin(cs)]
            e = sum((A.n_T[A.cohort.eq(c0)].sum() * Tc[c0][0] / Tc[c0][1]) for c0 in cs)
            r = dict(
                cohort=nm,
                people=z.person.nunique(),
                fibroblasts=len(z),
                CXCL13_counts=int(z.n_CXCL13.sum()),
                expected_from_T=e,
                with_T_transcripts=(z.n_T > 0).mean(),
            )
            for tag, y in (("all", z), ("no_T", z[z.n_T == 0])):
                r[f"above_{tag}"], r[f"below_{tag}"] = (
                    (y.n_CXCL13[y.above] > 0).mean(),
                    (y.n_CXCL13[~y.above] > 0).mean(),
                )
                w = (y.n_CXCL13 > 0).groupby([y.cohort, y.person]).mean().reset_index(name="rate")
                o, p, _ = link(w[["rate"]].to_numpy(), share[w.person].to_numpy(), w.cohort.to_numpy())
                r[f"rho_{tag}"], r[f"p_{tag}"] = o[0], p[0]
            rows.append(r)
        r = pd.DataFrame(rows)
        r.to_csv(RES / "other_ulcers_source.csv", index=False)
        print(r.round(4).to_string())
        z = foot_cells()
        S = {
            ("GSE165816", g): set(b)
            for g, b in z.reconstructed_raw_cell_id.str.split(":").str[1].groupby(z.gsm)
        }
        for co, f, _ in specimens():
            if f.suffix == ".h5":
                with h5py.File(f, "r") as z:
                    b = z["matrix/barcodes"][()].astype(str)
            else:
                b = pd.read_csv(str(f).replace("_matrix.mtx", "_barcodes.tsv"), header=None)[0].to_numpy(str)
            S[(co, f.name.split("_")[0])] = {x[:16] for x in b}
        K = list(S)
        o = pd.DataFrame(
            [
                dict(
                    cohort_1=a[0],
                    specimen_1=a[1],
                    cohort_2=b[0],
                    specimen_2=b[1],
                    shared=len(S[a] & S[b]),
                    share=len(S[a] & S[b]) / min(len(S[a]), len(S[b])),
                )
                for i, a in enumerate(K)
                for b in K[i + 1 :]
                if "GSE165816" != b[0]
            ]
        ).sort_values("share", ascending=False)
        o = pd.concat([o.head(1), o[o.cohort_1.eq("GSE165816")].head(1)])
        o.to_csv(RES / "other_ulcers_barcodes.csv", index=False)
        print(o.to_string())
