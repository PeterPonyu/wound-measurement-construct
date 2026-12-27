"""Correlation of mean and above-cut fraction expected from continuous scores, by assumed spread."""

from common import *
from scipy.special import expit, logit
from scipy.stats import spearmanr

f = foot_cells()
f = f[f.celltype.eq("fibroblast") & f.role.eq("discovery_foot")]
f = f.assign(y=f.topic_0.astype(float))
f["l"] = logit(f.y.clip(1e-6, 1 - 1e-6))
g = f.groupby("gsm").agg(M=("y", "mean"), n=("y", "size"), sd=("l", "std"), lm=("l", "mean"))
ob = spearmanr(g.M, f.assign(h=f.y > CUT).groupby("gsm").h.mean())[0]
rows = []
r = np.random.default_rng(20261226)
print(
    "observed rho",
    round(ob, 4),
    "| within-specimen logit SD median",
    round(g.sd.median(), 3),
    "range",
    g.sd.min().round(2),
    g.sd.max().round(2),
)
for name, centre, sd in [
    (f"SD {s}, centred on logit of mean", logit(g.M), np.full(len(g), s)) for s in (0.5, 0.75, 1.0, 1.25, 1.5)
] + [
    ("own SD, centred on logit of mean", logit(g.M), g.sd.to_numpy()),
    ("own SD, own logit mean", g.lm, g.sd.to_numpy()),
]:
    q = [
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
    rows.append(
        dict(
            setting=name,
            median_rho=np.median(q),
            p2_5=np.quantile(q, 0.025),
            p97_5=np.quantile(q, 0.975),
            share_reaching_observed=np.mean(np.array(q) >= ob - 1e-12),
        )
    )
d = pd.DataFrame(rows)
d.to_csv(RES / "continuous_scores.csv", index=False)
print(d.round(3).to_string())
