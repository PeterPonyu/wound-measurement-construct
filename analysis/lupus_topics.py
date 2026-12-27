"""Interferon genes in the topics fitted to whole lupus blood."""

import warnings

warnings.filterwarnings("ignore")
import anndata as ad
import scanpy as sc
from common import *
from scipy.stats import mannwhitneyu, spearmanr

D = WORK / "lupus"
X = sp.load_npz(D / "counts.npz").tocsr()
G = np.load(D / "genes.npy").astype(str)
o = pd.read_parquet(D / "cells.parquet")
ok = np.flatnonzero((np.asarray((X > 0).sum(0)).ravel() >= 10) & ~technical_gene_mask(G))
hv = ad.AnnData(X[:, ok].astype(np.float32), var=pd.DataFrame(index=G[ok]))
sc.pp.highly_variable_genes(hv, flavor="seurat_v3", n_top_genes=7000)
ix = ok[np.flatnonzero(hv.var.highly_variable)]
panel = G[ix]
Xg = to_gpu(library_normalize(X[:, ix]))
who = o.groupby("donor_id").disease.first().ne("normal")
cm = o.author_cell_type.eq("cM").to_numpy()
ifn = [g for g in hallmark("INTERFERON_ALPHA_RESPONSE") if g in set(G)]
Lib = np.asarray(X.sum(1)).ravel()
S = np.log1p(np.asarray(X[:, pd.Index(G).get_indexer(ifn)].todense()) * (1e4 / Lib)[:, None]).mean(1)
dn = o.donor_id.to_numpy()


def con(v, m):
    t = pd.Series(v[m]).groupby(dn[m]).mean()
    y = who[t.index].to_numpy()
    r = mannwhitneyu(t[y], t[~y])
    return r.statistic / (y.sum() * (~y).sum()), r.pvalue


a, p = con(S, cm)
a2, p2 = con(S, np.ones(len(o), bool))
f = pd.Series(cm.astype(float)).groupby(dn).mean()
y = who[f.index].to_numpy()
print(
    f"Hallmark interferon-alpha mean, classical monocytes: AUC {a:.3f} p {p:.1e} | all cells AUC {a2:.3f} p {p2:.1e} | monocyte fraction: lupus {f[y].mean():.3f} control {f[~y].mean():.3f} p {mannwhitneyu(f[y], f[~y]).pvalue:.1e}"
)
rows = []
for s in range(3):
    m = TopicModel(7000, num_topics=15, hidden_dim=256)
    m.load_state_dict(torch.load(WORK / f"lupus_fits/all_{s}.pt", map_location="cpu", weights_only=True))
    m.eval().to(DEV)
    T = theta(m, Xg)
    b = beta(m)
    inp = np.isin(panel, ifn)
    for k in range(15):
        u, q = con(T[:, k], cm)
        rows.append(
            dict(
                seed=s,
                topic=k,
                ifn_decoder_mass=b[k][inp].sum(),
                rho_ifn_in_cM=spearmanr(T[cm, k], S[cm])[0],
                cM_mean=T[cm, k].mean(),
                cM_auc=u,
                cM_p=q,
                top8=" ".join(panel[np.argsort(-b[k])[:8]]),
            )
        )
d = pd.DataFrame(rows)
d.to_csv(RES / "lupus_topics.csv", index=False)
print("panel share of interferon genes:", round(inp.mean(), 4))
pd.set_option("display.width", 250)
for s, b in d.groupby("seed"):
    print(b.sort_values("rho_ifn_in_cM", ascending=False).head(3).round(4).to_string())
