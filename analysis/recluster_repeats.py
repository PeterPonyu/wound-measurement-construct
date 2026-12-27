"""Clustering repeated with ten Harmony seeds.
Usage: recluster_repeats.py <seed 0 to 9> | table"""

import warnings

warnings.filterwarnings("ignore")
import anndata as ad
import harmonypy
import scanpy as sc
from common import *

G6 = ["MMP1", "MMP3", "MMP11", "HIF1A", "CHI3L1", "TNFAIP6"]
RESO = [0.3, 0.4, 0.6, 0.8, 1.0, 1.5]
O = WORK / "cluster_repeats"
O.mkdir(exist_ok=True)
if sys.argv[1] != "table":
    s = int(sys.argv[1])
    A = ad.read_h5ad(WORK / "foot_fibroblasts.h5ad")
    Z = np.asarray(
        harmonypy.run_harmony(A.obsm["X_pca"], A.obs, "gsm", random_state=s, max_iter_harmony=20).Z_corr
    )
    A.obsm["X_h"] = Z.T if Z.shape[0] == 50 else Z
    sc.pp.neighbors(A, n_neighbors=15, use_rep="X_h", random_state=0)
    X = pd.DataFrame(np.asarray(A[:, G6].X.todense()), columns=G6)
    X = (X - X.mean()) / X.std()
    ob = A.obs.reset_index(drop=True)
    rows = []
    for r in RESO:
        sc.tl.leiden(
            A, resolution=r, key_added="c", random_state=0, flavor="igraph", n_iterations=-1, directed=False
        )
        l = A.obs.c.astype(int).to_numpy()
        k = X.groupby(l).mean().mean(1).idxmax()
        i = l == k
        t = ob.assign(i=i).groupby(["patient_id", "group"], observed=True).i.mean().reset_index(name="F")
        g = group_contrasts(t, ("F",)).set_index("contrast")
        h, u, d = (g.loc[q] for q in ("healed_vs_not", "ulcer_vs_15_intact", "ulcer_vs_6_diabetic"))
        rows.append(
            dict(
                seed=s,
                resolution=r,
                clusters=len(set(l)),
                cells=int(i.sum()),
                healed=h.mean1,
                not_healed=h.mean2,
                difference=h["diff"],
                p_mean=h.p_mean,
                p_rank=h.p_rank,
                ulcer_auc15=u.auc,
                ulcer_p15=u.p_rank,
                ulcer_auc6=d.auc,
                ulcer_p6=d.p_rank,
                above_cut_in=float((ob.topic_0[i] > CUT).mean()),
                share_of_high_cells=float(i[ob.topic_0 > CUT].mean()),
            )
        )
    pd.DataFrame(rows).to_csv(O / f"{s}.csv", index=False)
else:
    T = pd.concat([pd.read_csv(p) for p in sorted(O.glob("*.csv"))])
    assert T.seed.nunique() == 10
    T.to_csv(RES / "cluster_repeats.csv", index=False)
    print(T.groupby("resolution").agg(["min", "median", "max"]).round(3).T.to_string())
    print(
        "positive",
        (T.difference > 0).mean(),
        "p<.05",
        T.assign(s=T.p_mean < 0.05, big=T.cells > 4000).groupby(["big", "s"]).size(),
    )
