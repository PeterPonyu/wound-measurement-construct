"""Patient permutation tests and detection with 7 against 4 people, in 64-bit precision."""

from common import *

E = np.array([np.isin(np.arange(11), q) for q in itertools.combinations(range(11), 7)])
rows = []
NAME = {"a9b_lupus": "lupus_blood", "a9c_monocytes": "lupus_monocytes"}


def pp(v, H, tol=1e-9):
    s = H @ v
    n = H[0].sum()
    d = np.abs(s / n - (v.sum() - s) / (len(v) - n))
    return float((d >= d[0] - tol).mean())


for tab, dr in (("a9b_lupus", "lupus_fits"), ("a9c_monocytes", "lupus_cM_fits")):
    T = pd.read_csv(RES / f"{NAME[tab]}.csv")
    for f in sorted((WORK / dr).glob("*_people.csv")):
        kind, seed = f.stem.replace("_people", "").split("_")
        seed = int(seed)
        g = pd.read_csv(f)
        y = g.sle.to_numpy(bool)
        v = g.M.to_numpy(np.float64)
        r = np.random.default_rng([20261226, 11, seed])
        if len(y) == 11:
            o = np.r_[np.flatnonzero(y), np.flatnonzero(~y)]
            p = pp(v[o], E)
        else:
            p = pp(v, np.vstack([y] + [r.permutation(y) for _ in range(10000)]))
        row = dict(analysis=NAME[tab], kind=kind, seed=seed, p_mean=p)
        if kind == "all":
            a, b = v[y], v[~y]
            n = 4000
            row["power"] = np.mean(
                [pp(np.r_[r.choice(a, 7, False), r.choice(b, 4, False)], E) < 0.05 for _ in range(n)]
            )
            row["controls_only"] = np.mean([pp(r.choice(b, 11, False), E) < 0.05 for _ in range(n)])
        i = T.index[(T.seed == seed) & (T.kind.eq(kind) if "kind" in T else True)]
        for k, names in (
            ("p_mean", ("M_p_mean", "p_mean")),
            ("power", ("power", "power_7v4")),
            ("controls_only", ("false_pos", "controls_only")),
        ):
            if k in row:
                T.loc[i, next(c for c in names if c in T)] = row[k]
        rows.append(row)
    T.to_csv(RES / f"{NAME[tab]}.csv", index=False)
d = pd.DataFrame(rows)
d.to_csv(RES / "lupus_patient_tests.csv", index=False)
print(d.round(5).to_string())
