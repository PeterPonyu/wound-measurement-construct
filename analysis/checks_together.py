"""The checks applied together in simulated cohorts, and the number of people needed."""

from scipy.stats import mannwhitneyu as mw
from simulated_people import *

RHO = VB / VP
TLB = np.linalg.cholesky(TC * RHO)


def joint(a):
    auc, nb, n1, n0, seed = a
    r = np.random.default_rng([20261226, 71, seed, int(auc * 100), nb, n1])
    n = n1 + n0
    y = np.r_[np.ones(n1), np.zeros(n0)].astype(bool)
    L = TMU + (TL @ r.standard_normal((15, n))).T
    L[:, 0] += np.sqrt(2) * norm.ppf(auc) * np.sqrt(TC[0, 0] * (1 + RHO / nb)) * y
    ix = np.repeat(np.arange(n), nb)
    B = np.exp(L[ix] + (TLB @ r.standard_normal((15, n * nb))).T)
    k = r.integers(len(NC), size=n * nb)
    nc = NC[k]
    yb = y[ix]
    P = np.stack([np.bincount(ix, B[:, j]) for j in range(15)], 1) / nb
    o = {}
    q = (nc[yb] @ B[yb] / nc[yb].sum()) / (nc[~yb] @ B[~yb] / nc[~yb].sum())
    j = int(q.argmax())
    cell = [
        B[b, j] * np.exp(SDW[k[b]] * r.standard_normal(nc[b]) - SDW[k[b]] ** 2 / 2) for b in range(n * nb)
    ]
    o["cells"] = (
        j,
        mw(
            np.concatenate([c for c, h in zip(cell, yb) if h]),
            np.concatenate([c for c, h in zip(cell, yb) if not h]),
        ).pvalue,
    )
    q = B[yb].mean(0) / B[~yb].mean(0)
    j = int(q.argmax())
    o["biopsies"] = (j, mw(B[yb, j], B[~yb, j]).pvalue)
    q = P[y].mean(0) / P[~y].mean(0)
    j = int(q.argmax())
    p3 = pat_p(P[:, j], y, r)
    o["patients"] = (j, p3)
    H = perm(y, r)
    m = y.sum()
    R = (H @ P / m) / ((~H) @ P / (n - m))
    p4 = float((R.max(1) >= q[j] - 1e-12).mean())
    o["calibrated"] = (j, p4)
    o["both"] = (j, max(p3, p4))
    return {
        f"{u}_{s}": v
        for u, (t, p) in o.items()
        for s, v in (("sig", p < 0.05), ("right", p < 0.05 and t == 0))
    }


def grid(a):
    auc, seed = a
    r = np.random.default_rng([20261226, 72, seed, int(auc * 100)])
    y, o = cohort(r, "continuous", auc, 1, 7, 4)
    return pat_p(np.array([s.mean() for _, s in o]), y, r) < 0.05


def draws(v, w, n1, n0, r, B=2000):
    """Rank test of n1 v n0 people drawn without replacement; exact null from relabelling of ranks is replaced by the exact U distribution (no ties occur)."""
    s = 0
    for _ in range(B):
        s += (
            mw(
                r.choice(v, n1, replace=False),
                r.choice(w, n0, replace=False),
                method="exact" if n1 <= 25 else "asymptotic",
            ).pvalue
            < 0.05
        )
    return s / B


def job(a):
    kind, seed, n1, n0, tag = a
    L = pd.read_csv(RES / "lupus_people.csv")
    L = L[L.scope.eq("monocytes") & L.seed.eq(seed)]
    c, l = L.M[~L.lupus].to_numpy(), L.M[L.lupus].to_numpy()
    r = np.random.default_rng([20261226, 73, seed, n1, n0, kind == "null"])
    if kind == "null":
        z = [
            mw(
                *np.split(r.permutation(c)[: n1 + n0], [n1]), method="exact" if n1 <= 25 else "asymptotic"
            ).pvalue
            < 0.05
            for _ in range(2000)
        ]
        p = float(np.mean(z))
    else:
        p = draws(l, c, n1, n0, r)
    return dict(kind=kind, seed=seed, n1=n1, n0=n0, detected=p)


if __name__ == "__main__":
    B = 2000
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    with ProcessPoolExecutor(14) as ex:
        out = []
        for auc in (0.5, 0.9):
            for nb in (1, 2):
                for n in ((7, 4), (25, 15)):
                    q = pd.DataFrame(ex.map(joint, [(auc, nb, *n, s) for s in range(B)], chunksize=20))
                    out.append(dict(auc=auc, biopsies=nb, n1=n[0], n0=n[1], reps=B, **q.mean().to_dict()))
        r = pd.DataFrame(out)
        r.to_csv(RES / "simulated_checks_together.csv", index=False)
        print(
            (r.set_index(["auc", "biopsies", "n1"]).drop(columns=["n0", "reps"]) * 100).round(1).T.to_string()
        )
        G = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
        g = pd.DataFrame(
            [
                dict(
                    auc=a,
                    detected=float(np.mean(list(ex.map(grid, [(a, s) for s in range(B)], chunksize=20)))),
                )
                for a in G
            ]
        )
        g.to_csv(RES / "simulated_detection.csv", index=False)
        print(g.to_string())
        print("AUC for 80%:", np.interp(0.8, g.detected, g.auc))
        N = [4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40]
        J = (
            [("lupus", s, n, n, "") for s in range(3) for n in N]
            + [("lupus", s, 7, 4, "") for s in range(3)]
            + [("null", s, n, n, "") for s in range(3) for n in (4, 6, 10, 15, 20)]
        )
        d = pd.DataFrame(ex.map(job, J))
        d.to_csv(RES / "people_needed.csv", index=False)
        print(
            d.pivot_table(index=["kind", "n1", "n0"], columns="seed", values="detected").round(3).to_string()
        )
        for s in range(3):
            t = d[d.kind.eq("lupus") & d.seed.eq(s) & d.n1.eq(d.n0)].sort_values("n1")
            print("n for 80%", s, np.interp(0.8, t.detected, t.n1))
