"""Ulcer contrast with one covariate at a time held fixed (rank regression, Freedman-Lane permutation)."""

from common import *
from scipy.stats import rankdata, spearmanr

c = foot_cells()
rows = []
for (p, g), b in c.groupby(["patient_id", "group"]):
    f = b[b.celltype.eq("fibroblast")]
    sh = lambda *k: b.celltype.isin(k).mean()
    rows.append(
        dict(
            patient_id=p,
            group=g,
            M=f.topic_0.mean(),
            W=(f.topic_0 > CUT).mean(),
            n_cells=len(b),
            n_fib=len(f),
            B_plasma=sh("b_plasma"),
            immune=sh("myeloid", "t_cell", "b_plasma", "mast"),
            keratinocyte=sh("keratinocyte"),
            fibro_UMI=f.library_size.median(),
        )
    )
d = pd.DataFrame(rows)
d.to_csv(RES / "composition_people.csv", index=False)
u = d.group.isin(ULCER).to_numpy()
dm = d.group.eq("DM").to_numpy()
COV = ["fibro_UMI", "immune", "keratinocyte", "B_plasma"]


def fl(y, g, Z, B=100000, seed=20261226):
    n = len(y)
    Z = np.column_stack([np.ones(n)] + Z)
    H = Z @ np.linalg.pinv(Z)
    rg = g - H @ g
    ry = y - H @ y

    def t(a):
        r = a - a @ H.T
        b = r @ rg / (rg @ rg)
        return b, b / np.sqrt(((r - np.outer(b, rg)) ** 2).sum(1))

    b0, t0 = t(y[None])
    r = np.random.default_rng(seed)
    k = 0
    for _ in range(10):
        k += (
            np.abs(t(H @ y + ry[r.permuted(np.tile(np.arange(n), (B // 10, 1)), axis=1)])[1])
            >= abs(t0[0]) - 1e-12
        ).sum()
    return b0[0], (1 + k) / (B + 1)


def bs(e, y, cov, B=10000, seed=20261226):
    r = np.random.default_rng(seed)
    a, b = np.flatnonzero(e.u), np.flatnonzero(~e.u)
    I = np.hstack([a[r.integers(0, len(a), (B, len(a)))], b[r.integers(0, len(b), (B, len(b)))]])
    g = np.r_[np.ones(len(a)), np.zeros(len(b))]
    g = g - g.mean()
    Y = rankdata(e[y].to_numpy()[I], axis=1)
    Y = Y - Y.mean(1, keepdims=True)
    G = np.tile(g, (B, 1))
    if cov:
        Z = rankdata(e[cov].to_numpy()[I], axis=1)
        Z = Z - Z.mean(1, keepdims=True)
        zz = (Z * Z).sum(1, keepdims=True)
        Y = Y - Z * (Z * Y).sum(1, keepdims=True) / zz
        G = G - Z * (Z * G).sum(1, keepdims=True) / zz
    return np.nanquantile((G * Y).sum(1) / (G * G).sum(1), [0.025, 0.975])


out = []
for name, keep in (("15_intact", np.ones(len(d), bool)), ("6_diabetic", u | dm)):
    e = d[keep].assign(u=u[keep]).reset_index(drop=True)
    for y in ("M", "W"):
        for cov in [None] + COV:
            b, p = fl(rankdata(e[y]), e.u.to_numpy(float), [rankdata(e[cov])] if cov else [])
            lo, hi = bs(e, y, cov)
            out.append(
                dict(against=name, readout=y, adjusted_for=cov or "none", rank_diff=b, lo=lo, hi=hi, p=p)
            )
o = pd.DataFrame(out)
o.to_csv(RES / "composition_adjusted_contrasts.csv", index=False)
print(o.round(3).to_string())
r = []
for k in COV + ["M", "W"]:
    a, b, s = d[k][u], d[k][~u], d[k][dm]
    lo, hi = max(a.min(), b.min()), min(a.max(), b.max())
    r.append(
        dict(
            variable=k,
            ulcer_median=a.median(),
            ulcer_min=a.min(),
            ulcer_max=a.max(),
            intact_median=b.median(),
            intact_min=b.min(),
            intact_max=b.max(),
            diabetic_median=s.median(),
            auc=exact_mw(a, b)[1],
            p_rank=exact_mw(a, b)[0],
            people_in_common_range=int(d[k].between(lo, hi).sum()),
            ulcers_in_common_range=int(a.between(lo, hi).sum()),
            rho_M_all=spearmanr(d.M, d[k])[0],
            rho_W_all=spearmanr(d.W, d[k])[0],
            rho_W_ulcer=spearmanr(d.W[u], d[k][u])[0],
            rho_W_intact=spearmanr(d.W[~u], d[k][~u])[0],
            rho_M_intact=spearmanr(d.M[~u], d[k][~u])[0],
        )
    )
r = pd.DataFrame(r)
r.to_csv(RES / "composition_covariates.csv", index=False)
print(r.round(4).T.to_string())
