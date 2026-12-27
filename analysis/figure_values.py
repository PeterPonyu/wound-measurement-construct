"""Values that the figures need beyond the result tables.
Usage: figure_values.py lupus | continuous | embed"""

import warnings

warnings.filterwarnings("ignore")
from common import *
from scipy.special import expit, logit
from scipy.stats import spearmanr

OUT = RES
torch.set_num_threads(8)
job = sys.argv[1]
if job == "lupus":
    import anndata as ad
    import scanpy as sc

    IFN = set(hallmark("INTERFERON_ALPHA_RESPONSE"))
    null, ppl, att = [], [], []
    for scope, d, fits in (
        ("whole blood", "lupus", "lupus_fits"),
        ("monocytes", "lupus_cM", "lupus_cM_fits"),
    ):
        D = WORK / d
        X0 = sp.load_npz(D / "counts.npz").tocsr()
        G = np.load(D / "genes.npy").astype(str)
        o = pd.read_parquet(D / "cells.parquet")
        if scope == "monocytes":
            nn = (o.groupby("donor_id").disease.transform("size") >= 30).to_numpy()
            X0 = X0[np.flatnonzero(nn)]
            o = o[nn]
        o = o.reset_index(drop=True)
        who = o.groupby("donor_id").disease.first().ne("normal")
        ok = np.flatnonzero((np.asarray((X0 > 0).sum(0)).ravel() >= 10) & ~technical_gene_mask(G))
        hv = ad.AnnData(X0[:, ok].astype(np.float32), var=pd.DataFrame(index=G[ok]))
        sc.pp.highly_variable_genes(hv, flavor="seurat_v3", n_top_genes=7000)
        ix = np.flatnonzero(hv.var.highly_variable)
        panel = G[ok][ix].astype(str)
        Xg = to_gpu(library_normalize(X0[:, ok[ix]]).tocsr())
        for seed in range(3):
            J = json.loads((WORK / fits / f"all_{seed}.json").read_text())
            S = torch.load(WORK / fits / f"all_{seed}.pt", map_location="cpu", weights_only=True)
            m = TopicModel(len(panel), num_topics=15, hidden_dim=256)
            m.load_state_dict(S)
            m.eval().to(DEV)
            [p.requires_grad_(False) for p in m.parameters()]
            T = theta(m, Xg)
            k = J["topic"]
            pt = pd.DataFrame(T).groupby(o.donor_id.to_numpy()).mean()
            y = who[pt.index].to_numpy()
            r = np.random.default_rng([20261226, 9, seed])
            H = np.vstack([y] + [r.permutation(y) for _ in range(10000)])
            V = pt.to_numpy(float)
            n1 = y.sum()
            R = (H @ V / n1) / ((~H) @ V / (len(y) - n1))
            ob = V[y].mean(0) / V[~y].mean(0)
            assert int(ob.argmax()) == k and abs(ob[k] - J["ratio"]) < 1e-4, (
                scope,
                seed,
                ob.max(),
                J["ratio"],
            )
            null += [dict(scope=scope, seed=seed, kind="relabelled", ratio=v) for v in R[1:].max(1)] + [
                dict(scope=scope, seed=seed, kind="observed", ratio=v) for v in ob
            ]
            cm = o.author_cell_type.eq("cM").to_numpy()
            q = pd.DataFrame(dict(donor=o.donor_id, y=T[:, k], cm=cm))
            g = q[q.cm].groupby("donor").y.agg(M="mean", n="size")
            g["monocyte_fraction"] = q.groupby("donor").cm.mean()
            g["all_cell_mean"] = q.groupby("donor").y.mean()
            g["lupus"] = who[g.index]
            b = g.M[g.lupus].mean()
            assert abs(b - J["readout"]["M"]["sle"]) < 2e-3, (b, J["readout"]["M"]["sle"])
            ppl.append(g.reset_index(drop=True).assign(scope=scope, seed=seed))
            xc = Xg[torch.from_numpy(np.flatnonzero(cm)).to(DEV)]
            h = T[cm, k] > J["cut"]
            low = xc[torch.from_numpy(np.flatnonzero(~h)).to(DEV)].mean(0)
            a = pd.Series(
                ig(m, xc[torch.from_numpy(np.flatnonzero(h)[:6000]).to(DEV)], low[None], k).mean(0), panel
            ).sort_values(ascending=False)
            assert set(a.index[:12]) == set(J["top12_attribution"])
            att.append(
                pd.DataFrame(
                    dict(
                        gene=a.index[:40],
                        attribution=a.to_numpy()[:40],
                        positive_total=float(a.clip(lower=0).sum()),
                        interferon_alpha=[x in IFN for x in a.index[:40]],
                        scope=scope,
                        seed=seed,
                    )
                )
            )
            print(scope, seed, "ok", flush=True)
        del Xg
    pd.DataFrame(null).to_parquet(OUT / "lupus_ratios.parquet")
    pd.concat(ppl).to_csv(OUT / "lupus_people.csv", index=False)
    pd.concat(att).to_csv(OUT / "lupus_attribution.csv", index=False)
elif job == "continuous":  # the draws behind p1_continuous.csv, same seed and order
    f = foot_cells()
    f = f[f.celltype.eq("fibroblast") & f.role.eq("discovery_foot")]
    f = f.assign(y=f.topic_0.astype(float))
    f["l"] = logit(f.y.clip(1e-6, 1 - 1e-6))
    g = f.groupby("gsm").agg(M=("y", "mean"), n=("y", "size"), sd=("l", "std"), lm=("l", "mean"))
    r = np.random.default_rng(20261226)
    o = {}
    for name, centre, sd in [
        (f"SD {s}, centred on logit of mean", logit(g.M), np.full(len(g), s))
        for s in (0.5, 0.75, 1.0, 1.25, 1.5)
    ] + [
        ("own SD, centred on logit of mean", logit(g.M), g.sd.to_numpy()),
        ("own SD, own logit mean", g.lm, g.sd.to_numpy()),
    ]:
        o[name] = [
            spearmanr(
                *zip(
                    *[
                        (v.mean(), (v > CUT).mean())
                        for v in (expit(c + s * r.standard_normal(n)) for c, s, n in zip(centre, sd, g.n))
                    ]
                )
            )[0]
            for _ in range(2000)
        ]
    d = pd.DataFrame(o)
    t = pd.read_csv(RES / "continuous_scores.csv").set_index("setting")
    assert np.allclose(d.median(), t.median_rho[d.columns])
    d.to_csv(OUT / "continuous_draws.csv", index=False)
    print("continuous ok")
else:  # display embeddings only; no result depends on them
    import anndata as ad
    import scanpy as sc

    A = ad.read_h5ad(WORK / "foot_fibroblasts.h5ad")
    L = pd.read_parquet(DATA / "fibroblast_clusters.parquet")
    sc.pp.neighbors(A, n_neighbors=15, use_rep="X_h", random_state=0)
    sc.tl.umap(A, random_state=0)
    pd.DataFrame(A.obsm["X_umap"], columns=["x", "y"]).assign(
        cluster=L["h1_r0.6"].to_numpy(),
        topic_0=A.obs.topic_0.to_numpy(),
        patient_id=A.obs.patient_id.astype(str).to_numpy(),
        group=A.obs.group.astype(str).to_numpy(),
    ).to_parquet(OUT / "fibroblast_umap.parquet")
    print("fibroblast umap ok", flush=True)
    del A
    c = foot_cells()
    c = c[c.role.eq("discovery_foot")]
    C, m = panel_counts(c)
    B = ad.AnnData(C.astype(np.float32), var=pd.DataFrame(index=PANEL))
    B.obs["gsm"] = m.gsm.astype(str).to_numpy()
    sc.pp.normalize_total(B, target_sum=1e4)
    sc.pp.log1p(B)
    sc.pp.highly_variable_genes(B, n_top_genes=2000, batch_key="gsm")
    B = B[:, B.var.highly_variable].copy()
    sc.pp.scale(B, max_value=10)
    sc.pp.pca(B, n_comps=40, random_state=0)
    import harmonypy

    h = harmonypy.run_harmony(B.obsm["X_pca"], B.obs, "gsm", random_state=0, max_iter_harmony=10)
    Z = np.asarray(h.Z_corr)
    B.obsm["X_h"] = Z.T if Z.shape[0] == 40 else Z
    sc.pp.neighbors(B, n_neighbors=20, use_rep="X_h", random_state=0)
    sc.tl.umap(B, random_state=0)
    pd.DataFrame(B.obsm["X_umap"], columns=["x", "y"]).assign(
        celltype=m.celltype.to_numpy(),
        topic_0=m.topic_0.to_numpy(),
        gsm=m.gsm.to_numpy(),
        group=m.group.to_numpy(),
    ).to_parquet(OUT / "discovery_umap.parquet")
    print("discovery umap ok", len(m))
