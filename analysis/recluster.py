"""Clustering of all foot fibroblasts without outcome labels.
Usage: recluster.py prep | table | run <0 or 1: harmony> | table new

`table` uses the stored labels (data/fibroblast_clusters.parquet); `table new` those written by `run`.
Harmony gives slightly different clusters with another number of threads or seed; see recluster_repeats.py."""

import warnings

warnings.filterwarnings("ignore")
import anndata as ad
import scanpy as sc
from common import *

G6 = ["MMP1", "MMP3", "MMP11", "HIF1A", "CHI3L1", "TNFAIP6"]
RESO = [0.3, 0.4, 0.6, 0.8, 1.0, 1.5]
torch.set_num_threads(4)
if sys.argv[1] == "prep":
    f = foot_cells()
    f = f[f.celltype.eq("fibroblast")]
    allg = sorted(
        set().union(
            *[set(np.load(WORK / f"counts/{g}_names.npz")["genes"].astype(str)) for g in f.gsm.unique()]
        )
    )
    C, m = panel_counts(f, np.array(allg))
    k = np.asarray((C > 0).sum(0)).ravel() >= 10
    A = ad.AnnData(
        C[:, k].astype(np.float32),
        obs=m[["gsm", "patient_id", "group", "topic_0", "library_size"]].astype({"gsm": str}),
        var=pd.DataFrame(index=np.array(allg)[k]),
    )
    A.obs_names = m.reconstructed_raw_cell_id.astype(str).to_numpy()
    sc.pp.normalize_total(A, target_sum=1e4)
    sc.pp.log1p(A)
    sc.pp.highly_variable_genes(A, n_top_genes=2000, batch_key="gsm")
    print(A.shape, "six markers variable:", [g for g in G6 if A.var.highly_variable.get(g, False)])
    B = A[:, A.var.highly_variable].copy()
    sc.pp.scale(B, max_value=10)
    sc.pp.pca(B, n_comps=50, random_state=0)
    A.obsm["X_pca"] = B.obsm["X_pca"]
    import harmonypy

    h = harmonypy.run_harmony(A.obsm["X_pca"], A.obs, "gsm", random_state=0, max_iter_harmony=20)
    Z = np.asarray(h.Z_corr)
    A.obsm["X_h"] = Z.T if Z.shape[0] == 50 else Z
    A.write_h5ad(WORK / "foot_fibroblasts.h5ad")
elif sys.argv[1] == "run":
    A = ad.read_h5ad(WORK / "foot_fibroblasts.h5ad")
    H = int(sys.argv[2])
    sc.pp.neighbors(A, n_neighbors=15, use_rep="X_h" if H else "X_pca", random_state=0)
    o = {}
    for r in RESO:
        sc.tl.leiden(
            A, resolution=r, key_added="c", random_state=0, flavor="igraph", n_iterations=-1, directed=False
        )
        o[f"h{H}_r{r}"] = A.obs.c.astype(int).to_numpy()
    pd.DataFrame(o, index=A.obs_names).to_parquet(WORK / f"cluster_labels_{H}.parquet")
else:
    A = ad.read_h5ad(WORK / "foot_fibroblasts.h5ad")
    L = (
        pd.concat([pd.read_parquet(WORK / f"cluster_labels_{h}.parquet") for h in (1, 0)], axis=1)
        if len(sys.argv) > 2
        else pd.read_parquet(DATA / "fibroblast_clusters.parquet")
    )
    assert (L.index == A.obs_names).all()
    X = pd.DataFrame(np.asarray(A[:, G6].X.todense()), columns=G6)
    Z = (X - X.mean()) / X.std()
    ob = A.obs.reset_index(drop=True)
    rows, det = [], []
    for c in L:
        l = L[c].to_numpy()
        mu = X.groupby(l).mean()
        z = Z.groupby(l).mean().mean(1)
        n = pd.Series(l).value_counts()
        k = z.idxmax()
        top2 = int((mu.rank(ascending=False).loc[k] <= 2).sum())
        inn = l == k
        t = ob.assign(i=inn).groupby(["patient_id", "group"], observed=True).i.mean().reset_index(name="F")
        g = group_contrasts(t, ("F",)).set_index("contrast")
        h, u, d = (g.loc[q] for q in ("healed_vs_not", "ulcer_vs_15_intact", "ulcer_vs_6_diabetic"))
        rows.append(
            dict(
                setting=c,
                clusters=len(n),
                cluster=k,
                cells=int(n[k]),
                specimens=int(ob.gsm[inn].nunique()),
                max_person_share=float(ob.patient_id[inn].value_counts(normalize=True).max()),
                genes_top2=top2,
                accepted=top2 >= 4,
                mean_z=z[k],
                second_z=z.nlargest(2).iloc[1],
                healed=h.mean1,
                not_healed=h.mean2,
                diff=h["diff"],
                ci=h.diff_ci,
                p_mean=h.p_mean,
                p_rank=h.p_rank,
                auc=h.auc,
                ulcer_auc15=u.auc,
                ulcer_p15=u.p_rank,
                ulcer_auc6=d.auc,
                ulcer_p6=d.p_rank,
                topic0_in=float(ob.topic_0[inn].mean()),
                topic0_out=float(ob.topic_0[~inn].mean()),
                above_cut_in=float((ob.topic_0[inn] > CUT).mean()),
                share_of_high_cells=float(inn[ob.topic_0 > CUT].mean()),
            )
        )
        if c == "h1_r0.6":
            mu.assign(mean_z=z, cells=n).to_csv(RES / "clusters.csv")
            t.to_csv(RES / "cluster_people.csv", index=False)
    r = pd.DataFrame(rows)
    r.to_csv(RES / "cluster_settings.csv", index=False)
    pd.set_option("display.width", 300, "display.max_columns", 40)
    print(r.round(3).to_string())
    print(pd.read_csv(RES / "clusters.csv").round(3).to_string())
