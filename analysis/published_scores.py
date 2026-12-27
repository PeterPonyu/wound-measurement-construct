"""The four checks on published scores that were not learned here: the 50 Hallmark gene sets in lupus blood."""

from common import *
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(ROOT))
import checks

SETS = {}
for line in open(HALLMARK):
    p = line.rstrip("\n").split("\t")
    SETS[p[0].removeprefix("HALLMARK_")] = p[2:]
B = 20000


def load(name):
    D = WORK / name
    X, G = sp.load_npz(D / "counts.npz").tocsr(), np.load(D / "genes.npy").astype(str)
    o = pd.read_parquet(D / "cells.parquet")
    L = (library_normalize(X) * 1e4).tocsr()
    L.data = np.log1p(L.data)
    return L, G, o


def scores(L, G):
    """Mean log-normalized expression of the genes of each set."""
    at = {g: i for i, g in enumerate(G)}
    cols = {k: [at[g] for g in v if g in at] for k, v in SETS.items()}
    A = sp.csr_matrix(
        (np.concatenate([np.full(len(c), 1 / len(c)) for c in cols.values()]), (np.concatenate(list(cols.values())), np.repeat(np.arange(len(cols)), [len(c) for c in cols.values()]))),
        shape=(len(G), len(cols)),
    )  # fmt: skip
    return pd.DataFrame(np.asarray((L @ A).todense()), columns=list(cols)), cols


def search(P, y, r, draws=B):
    """Largest absolute standardized difference over the sets, and its p under exchanged labels."""
    Z = ((P - P.mean()) / P.std()).to_numpy()
    n, n1 = len(y), int(y.sum())
    H = np.vstack([y] + [r.permutation(y) for _ in range(draws)]) if comb(n, n1) > draws else np.array([np.isin(np.arange(n), c) for c in itertools.combinations(range(n), n1)])  # fmt: skip
    d = lambda h: np.abs(h @ Z / n1 - (~h) @ Z / (n - n1))
    obs = d(y[None])[0]
    k = int(obs.argmax())
    return k, float((d(H).max(1) >= obs[k] - 1e-9).mean()), float((d(H)[:, k] >= obs[k] - 1e-9).mean())


rows, detail, aucs = [], {}, {}
for name, label in (("lupus", "whole blood"), ("lupus_cM", "classical monocytes")):
    L, G, o = load(name)
    V, cols = scores(L, G)
    who, r = o.donor_id.to_numpy(), np.random.default_rng([20261226, 31])
    P = V.groupby(who).mean()
    n = V.groupby(who).size()
    P = P[n[P.index] >= 30]
    y = o.groupby("donor_id").disease.first().ne("normal")[P.index].to_numpy()
    k, pc, p1 = search(P, y, r)
    s = P.columns[k]
    order = P.apply(lambda v: mannwhitneyu(v[y], v[~y]).statistic / (y.sum() * (~y).sum()))
    keep = np.isin(who, P.index)
    # check 1: prevalence against intensity at the midpoint of a two-component mixture
    cut = gmm_midpoint(V[s])
    share = checks.decompose(V[s][keep], who[keep], cut).iloc[0]
    # check 2: contribution of each gene to the difference between groups; exact for a mean of genes
    E = pd.DataFrame(L[:, cols[s]].toarray(), columns=G[cols[s]]).groupby(who).mean().loc[P.index]
    c = ((E[y].mean() - E[~y].mean()) / len(cols[s])).sort_values(ascending=False)
    rows.append(dict(
        cells=label, people=f"{y.sum()} v {(~y).sum()}", selected_set=s, genes=len(cols[s]), auc=order[s],
        p_patients=p1, p_calibrated=pc, prevalence_share=share.prevalence, cut=cut,
        share_top5=c[:5].sum() / c.sum(), genes_for_half=int((c.cumsum() < c.sum() / 2).sum() + 1), leading=" ".join(c.index[:8]),
        interferon_alpha_auc=order["INTERFERON_ALPHA_RESPONSE"], sets_auc_above_08=int((order > 0.8).sum()),
    ))  # fmt: skip
    # composition of whole blood
    if name == "lupus":
        for ct, i in o.groupby("author_cell_type").groups.items():
            q = V[s].loc[i].groupby(who[i]).agg(["mean", "size"])
            q = q[q["size"] >= 10]
            z = o.groupby("donor_id").disease.first().ne("normal")[q.index].to_numpy()
            if min(z.sum(), (~z).sum()) >= 10:
                w = mannwhitneyu(q["mean"][z], q["mean"][~z])
                detail[f"{s} within {ct}"] = (len(z), w.statistic / (z.sum() * (~z).sum()), w.pvalue)
    # cells as units, and small cohorts of 7 patients and 4 controls
    Z, a, b = P.to_numpy(), np.flatnonzero(y), np.flatnonzero(~y)
    g = np.random.default_rng([20261226, 32])
    H = np.array([np.isin(np.arange(11), q) for q in itertools.combinations(range(11), 7)])
    ifn, hit = P.columns.get_loc("INTERFERON_ALPHA_RESPONSE"), []
    y11 = np.arange(11) < 7
    for _ in range(2000):
        T = Z[np.r_[g.choice(a, 7, False), g.choice(b, 4, False)]]
        T = (T - T.mean(0)) / T.std(0)
        d = np.abs(H @ T / 7 - (~H) @ T / 4)
        ob = np.abs(y11 @ T / 7 - (~y11) @ T / 4)
        j = ob.argmax()
        hit.append(
            (j == ifn, (d.max(1) >= ob[j] - 1e-9).mean() < 0.05, (d[:, ifn] >= ob[ifn] - 1e-9).mean() < 0.05)
        )
    hit = np.mean(hit, 0)
    rows[-1] |= dict(small_selects_ifn=hit[0], small_calibrated=hit[1], small_ifn_fixed=hit[2])
    aucs[label] = order
    print(label, order.sort_values(ascending=False).round(3).head(8).to_dict())
t = pd.DataFrame(rows)
t.to_csv(RES / "published_scores.csv", index=False)
pd.DataFrame(aucs).to_csv(RES / "published_scores_auc.csv", index_label="gene_set")
print(t.T.to_string())
d = pd.DataFrame([dict(contrast=k, people=v[0], auc=v[1], p_rank=v[2]) for k, v in detail.items()])
d.to_csv(RES / "published_scores_within_types.csv", index=False)
print(d.round(5).to_string())
