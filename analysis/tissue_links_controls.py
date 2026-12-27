"""Lineage links with sequencing depth held fixed, and shared genes against single intact donors.
Usage: tissue_links_controls.py lineages | shared"""

from common import *
from scipy.stats import rankdata

rng = np.random.default_rng(20261226)
if sys.argv[1] == "lineages":
    n = pd.read_csv(RES / "lineage_shares.csv")
    L = [c for c in n.columns if c not in ("patient_id", "group", "M")]
    d = pd.read_csv(RES / "composition_people.csv").set_index("patient_id").fibro_UMI[n.patient_id].to_numpy()
    u = n.group.isin(ULCER).to_numpy()
    rows = []
    for nm, s, C in (
        ("26 people, status and depth", np.ones(26, bool), [u.astype(float), rankdata(d)]),
        ("11 ulcer patients, depth", u, [rankdata(d[u])]),
    ):
        Z = np.column_stack([np.ones(s.sum())] + [np.asarray(c, float) for c in C])
        Q, _ = np.linalg.qr(Z)
        res = lambda A: A - Q @ (Q.T @ A)
        R = res(np.apply_along_axis(rankdata, 0, n.loc[s, L].to_numpy()).astype(float))
        y = res(rankdata(n.M[s]).astype(float))
        R /= np.sqrt((R**2).sum(0))
        o = R.T @ y / np.sqrt((y**2).sum())
        fit_ = rankdata(n.M[s]) - y
        N = np.empty((100000, len(L)))
        for b in range(100000):
            e = res(fit_ + y[rng.permutation(len(y))])
            N[b] = np.abs(R.T @ e / np.sqrt((e**2).sum()))
        mx = N.max(1)
        rows += [
            dict(
                people=nm,
                lineage=l,
                rho=o[i],
                p=float((N[:, i] >= abs(o[i]) - 1e-12).mean()),
                p_over_lineages=float((mx >= abs(o[i]) - 1e-12).mean()),
            )
            for i, l in enumerate(L)
        ]
    r = pd.DataFrame(rows)
    r.to_csv(RES / "lineage_links_depth.csv", index=False)
    print(r.round(4).to_string())
else:
    c = foot_cells()
    c = c[c.celltype.eq("fibroblast")]
    old = pd.read_csv(RES / "acute_attribution_differences.csv", index_col=0)
    X, k = panel_counts(c)
    P = to_gpu(X.multiply(1 / np.asarray(X.sum(1)).ravel()[:, None]))
    m = frozen_model()
    lo = torch.tensor(
        (k.topic_0 <= CUT).to_numpy() & k.gsm.isin(k.gsm[k.role.eq("discovery_foot")]).to_numpy(), device=DEV
    )
    base = P[lo].mean(0, keepdim=True)
    A = pd.DataFrame(ig(m, P, base, steps=64, bs=1024), columns=PANEL).groupby(k.patient_id.to_numpy()).mean()
    g = k.groupby("patient_id").group.first()[A.index]
    u = g.isin(ULCER)
    G = old.index
    A = A[G]
    full = A[u].mean() - A[~u].mean()
    print("agreement with stored profile", np.corrcoef(full, old.ulcer_minus_intact)[0, 1])
    T = lambda v: set(v.nlargest(50).index)
    D1 = [c_ for c_ in old.columns if c_.endswith("day1_minus_intact")]
    rows = []
    for p in A.index[~u]:
        rest = A[~u].drop(p).mean()
        rows.append(
            dict(
                donor=p,
                group=g[p],
                score=float(k.topic_0[k.patient_id.eq(p)].mean()),
                overlap_with_ulcer=len(T(A.loc[p] - rest) & T(A[u].mean() - rest)),
                overlap_with_day1=np.mean([len(T(A.loc[p] - rest) & T(old[q])) for q in D1]),
            )
        )
    r = pd.DataFrame(rows).sort_values("score", ascending=False)
    r.to_csv(RES / "shared_genes_intact_donors.csv", index=False)
    print(r.round(3).to_string())
