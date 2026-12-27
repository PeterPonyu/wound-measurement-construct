"""Topic model, search and checks in classical monocytes: three fits.
Usage: lupus_monocytes.py <worker> <workers> [steps]"""

import time
import warnings

import anndata as ad
import scanpy as sc
from common import *
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu, spearmanr

warnings.filterwarnings("ignore")
w, n = int(sys.argv[1]), int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
D = WORK / "lupus_cM"
OUT = WORK / ("lupus_cM_fits" if steps == 40000 else "lupus_cM_smoke")
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
X0 = sp.load_npz(D / "counts.npz").tocsr()
G = np.load(D / "genes.npy").astype(str)
o = pd.read_parquet(D / "cells.parquet")
sle = o.disease.ne("normal").to_numpy()
nn = o.groupby("donor_id").disease.transform("size") >= 30
X0 = X0[np.flatnonzero(nn)]
o = o[nn].reset_index(drop=True)
who = o.groupby("donor_id").disease.first().ne("normal")


def relabel(y, r, B=10000):
    return (
        np.array([np.isin(np.arange(11), q) for q in itertools.combinations(range(11), 7)])
        if len(y) == 11
        else np.vstack([y] + [r.permutation(y) for _ in range(B)])
    )


def pp(v, y, H):
    v = np.asarray(v, np.float64)
    s = H @ v
    n1 = y.sum()
    d = np.abs(s / n1 - (v.sum() - s) / (len(y) - n1))
    return float((d >= abs(v[y].mean() - v[~y].mean()) - 1e-9).mean())


for kind, seed in [("all", s) for s in range(3)][w::n]:
    f = OUT / f"{kind}_{seed}.json"
    if f.exists():
        continue
    t0 = time.time()
    r = np.random.default_rng([20261226, 9, seed])
    ppl = (
        who.index
        if kind == "all"
        else np.r_[r.choice(who.index[who], 7, replace=False), r.choice(who.index[~who], 4, replace=False)]
    )
    k_ = np.flatnonzero(o.donor_id.isin(ppl))
    X = X0[k_]
    c = o.iloc[k_].reset_index(drop=True)
    ok = np.flatnonzero((np.asarray((X > 0).sum(0)).ravel() >= 10) & ~technical_gene_mask(G))
    hv = ad.AnnData(X[:, ok].astype(np.float32), var=pd.DataFrame(index=G[ok]))
    sc.pp.highly_variable_genes(hv, flavor="seurat_v3", n_top_genes=7000)
    ix = np.flatnonzero(hv.var.highly_variable)
    panel = G[ok][ix]
    C = X[:, ok[ix]]
    P = library_normalize(C).tocsr()
    Xg = to_gpu(P)
    m, tr = fit(Xg, seed=seed, steps=steps)
    T = theta(m, Xg)
    pt = pd.DataFrame(T).groupby(c.donor_id.to_numpy()).mean()
    y = who[pt.index].to_numpy()
    H = relabel(y, r)
    V = pt.to_numpy(float)
    n1 = y.sum()
    R = (H @ V / n1) / ((~H) @ V / (len(y) - n1))
    ob = V[y].mean(0) / V[~y].mean(0)
    k = int(ob.argmax())
    p_search = float((R.max(1) >= ob[k] - 1e-12).mean())
    cm = c.author_cell_type.eq("cM").to_numpy()
    q = c[cm].assign(y=T[cm, k])
    cut = gmm_midpoint(q.y)
    q["h"] = q.y > cut
    g = q.groupby("donor_id").agg(M=("y", "mean"), W=("h", "mean"), n=("y", "size"))
    g = g[g.n >= 30]
    gy = who[g.index].to_numpy()
    Hg = relabel(gy, r) if len(g) != 11 or gy.sum() == 7 else None
    res = {}
    for v in ("M", "W"):
        a, b = g[v][gy].to_numpy(), g[v][~gy].to_numpy()
        res[v] = dict(
            sle=a.mean(),
            control=b.mean(),
            diff=a.mean() - b.mean(),
            diff_ci=boot(a, b, lambda a, b: a.mean(1) - b.mean(1)),
            auc=float(mannwhitneyu(a, b).statistic / (len(a) * len(b))),
            auc_ci=boot(a, b, auc_rows, 2000),
            p_rank=float(mannwhitneyu(a, b).pvalue),
            p_mean=pp(g[v].to_numpy(), gy, Hg) if Hg is not None else None,
        )
    z = q[q.donor_id.isin(g.index)]
    sh = {}
    for nm, ct in [("own", cut)] + [
        (f"q{int(100 * e)}", float(z.y.quantile(e))) for e in (0.5, 0.7, 0.8, 0.9, 0.95)
    ]:
        hh = z.y > ct
        lo, hi = z.y[~hh].mean(), z.y[hh].mean()
        W = z.assign(hh=hh).groupby("donor_id").hh.mean()
        A = (1 - W) * lo + W * hi
        sh[nm] = dict(cut=ct, prevalence=float(A.var(ddof=0) / z.groupby("donor_id").y.mean().var(ddof=0)))
    L = (
        z.assign(l=logit(z.y.astype(float).clip(1e-6, 1 - 1e-6)))
        .groupby("donor_id")
        .l.agg(["mean", "std", "size"])
    )
    nul = [
        spearmanr(
            *zip(
                *[
                    (e.mean(), (e > cut).mean())
                    for e in (
                        expit(a + b * r.standard_normal(int(s_))) for a, b, s_ in L.itertuples(index=False)
                    )
                ]
            )
        )[0]
        for _ in range(200)
    ]
    ro = float(spearmanr(g.M, g.W)[0])
    xc = Xg[torch.from_numpy(np.flatnonzero(cm)).to(DEV)]
    h = q.h.to_numpy()
    lowref, upm = (
        xc[torch.from_numpy(np.flatnonzero(~h)).to(DEV)].mean(0),
        xc[torch.from_numpy(np.flatnonzero(h)).to(DEV)].mean(0),
    )
    pn = pd.Index(panel.astype(str))
    A = pd.Series(ig(m, xc[torch.from_numpy(np.flatnonzero(h)[:6000]).to(DEV)], lowref[None], k).mean(0), pn)
    mean = pd.Series(xc.mean(0).cpu().numpy(), pn)
    det = pd.Series(np.asarray((C[np.flatnonzero(cm)] > 0).mean(0)).ravel(), pn)
    prof = A.where((upm > lowref).cpu().numpy(), 0)
    sets = {
        s: matched_null(prof, hallmark(s), mean, det)
        for s in (
            "INTERFERON_ALPHA_RESPONSE",
            "INTERFERON_GAMMA_RESPONSE",
            "INFLAMMATORY_RESPONSE",
            "TNFA_SIGNALING_VIA_NFKB",
        )
    }
    pw = None
    if kind == "all":
        v = g.M.to_numpy()
        r2 = np.random.default_rng([20261226, 10, seed])
        E = relabel(np.r_[np.ones(7), np.zeros(4)].astype(bool), r2)
        dr = lambda a, b: np.mean(
            [
                pp(np.r_[r2.choice(a, 7, False), r2.choice(b, 4, False)], np.arange(11) < 7, E) < 0.05
                for _ in range(2000)
            ]
        )
        pw = dict(
            true_groups=float(dr(v[gy], v[~gy])),
            controls_only=float(
                np.mean([pp(r2.choice(v[~gy], 11, False), np.arange(11) < 7, E) < 0.05 for _ in range(2000)])
            ),
        )
    b = beta(m)[k]
    ct = c.assign(y=T[:, k]).groupby("author_cell_type").y.mean().round(4).to_dict()
    d = dict(
        kind=kind,
        seed=seed,
        people=len(y),
        cells=len(c),
        panel=len(panel),
        topic=k,
        ratio=float(ob[k]),
        median_best_ratio=float(np.median(R.max(1))),
        p_search=p_search,
        ratios=np.sort(ob)[::-1].round(3).tolist(),
        readable_people=len(g),
        n_sle=int(gy.sum()),
        cut=cut,
        n_high=int(h.sum()),
        readout=res,
        variance_share=sh,
        rho=ro,
        rho_null_median=float(np.median(nul)),
        rho_null_p95=float(np.quantile(nul, 0.95)),
        gene_sets=sets,
        top12_decoder=list(pn[np.argsort(-b)[:12]]),
        top12_attribution=list(A.sort_values(ascending=False).index[:12]),
        loading_by_type=ct,
        power_7v4=pw,
        seconds=time.time() - t0,
    )
    f.write_text(json.dumps(d, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
    g.assign(sle=gy).to_csv(OUT / f"{kind}_{seed}_people.csv")
    torch.save(m.state_dict(), OUT / f"{kind}_{seed}.pt")
    print(
        kind,
        seed,
        "topic",
        k,
        "ratio",
        round(d["ratio"], 2),
        "p_search",
        p_search,
        "M",
        {a: res["M"][a] for a in ("auc", "p_rank", "p_mean")},
        "IFNa",
        sets["INTERFERON_ALPHA_RESPONSE"],
        d["top12_attribution"],
        pw,
        round(d["seconds"]),
        flush=True,
    )
