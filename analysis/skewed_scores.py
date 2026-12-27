"""Check 1 on the foot-skin score with symmetric and skewed continuous scores."""

from common import *
from scipy.special import expit, logit
from scipy.stats import johnsonsu, kurtosis, skew, skewnorm, spearmanr

KEEP = {}
f = foot_cells()
f = f[f.celltype.eq("fibroblast") & f.role.eq("discovery_foot")]
f = f.assign(l=logit(f.topic_0.astype(float).clip(1e-6, 1 - 1e-6)))
B = 4000
rows = []
rho = lambda Q: spearmanr([q.mean() for q in Q], [(q > CUT).mean() for q in Q])[0]
for unit, key in (("specimens", "gsm"), ("people", "patient_id")):
    L = [g.to_numpy() for _, g in f.groupby(key, observed=True).l]
    ob = rho([expit(x) for x in L])
    r = np.random.default_rng(20261227)
    fits = {
        "logit-normal, own mean and SD (simulated rule)": [
            (lambda n, m=x.mean(), s=x.std(): r.normal(m, s, n)) for x in L
        ],
        "skew-normal, fitted": [
            (lambda n, a=skewnorm.fit(x): skewnorm.rvs(*a, size=n, random_state=r)) for x in L
        ],
        "Johnson SU, fitted": [
            (lambda n, a=johnsonsu.fit(x): johnsonsu.rvs(*a, size=n, random_state=r)) for x in L
        ],
    }
    if unit == "specimens":
        print(
            "logit skewness",
            np.round(sorted(skew(x) for x in L), 2),
            "\nexcess kurtosis",
            np.round(sorted(kurtosis(x) for x in L), 2),
        )
    for nm, fs in fits.items():
        q = np.array([rho([expit(d(len(x))) for d, x in zip(fs, L)]) for _ in range(B)])
        KEEP[(unit, nm)] = q
        rows.append(
            dict(
                unit=unit,
                n=len(L),
                construction=nm,
                observed=ob,
                median=np.median(q),
                p95=np.quantile(q, 0.95),
                share_reaching=np.mean(q >= ob - 1e-12),
                state_called=bool(ob > np.quantile(q, 0.95)),
            )
        )
pd.DataFrame({nm: q[:2000] for (u, nm), q in KEEP.items() if u == "specimens"}).to_csv(
    RES / "check1_shapes.csv", index=False
)
d = pd.DataFrame(rows)
d.to_csv(RES / "skewed_scores.csv", index=False)
print(d.round(4).to_string())
