"""Check 1 on continuous, single-peaked but skewed scores; the skew is fitted to each ulcer biopsy."""

import simulated_people as P
from scipy.stats import skewnorm
from simulated_people import *

SH = [skewnorm.fit(x.to_numpy())[0] for _, x in P.f.groupby(["patient_id", "gsm"]).l]
assert len(SH) == len(NC)


def one(seed):
    r = np.random.default_rng([20261227, 1, seed])
    S = []
    for _ in range(25):
        k = r.integers(len(NC))
        m = int(NC[k])
        a = SH[k]
        mu, v = skewnorm.stats(a)
        z = MU + np.sqrt(VP) * r.standard_normal() + np.sqrt(VB) * r.standard_normal()
        S.append(expit(z + SDW[k] * (skewnorm.rvs(a, size=m, random_state=r) - mu) / np.sqrt(v)))
    x = np.concatenate(S)
    cut = float(GaussianMixture(2, random_state=0).fit(x[:, None]).means_.mean())
    rho = lambda Q: spearmanr([q.mean() for q in Q], [(q > cut).mean() for q in Q])[0]
    ob = rho(S)
    L = [logit(np.clip(s, 1e-6, 1 - 1e-6)) for s in S]
    nul = [rho([expit(l.mean() + l.std() * r.standard_normal(len(l))) for l in L]) for _ in range(200)]
    return dict(
        kind="continuous_skewed",
        rho=ob,
        null_p95=float(np.quantile(nul, 0.95)),
        check_state=bool(ob > np.quantile(nul, 0.95)),
    )


if __name__ == "__main__":
    print("skew-normal shapes", np.round(sorted(SH), 1))
    with ProcessPoolExecutor(12) as ex:
        q = pd.DataFrame(ex.map(one, range(500), chunksize=5))
    q.to_csv(RES / "simulated_check1_skewed.csv", index=False)
    print("states called", q.check_state.mean(), "of", len(q))
