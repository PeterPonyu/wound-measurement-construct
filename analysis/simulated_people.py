"""Simulated cohorts with known truth for checks 1, 3 and 4. Spreads come from the ulcer patients, without healing labels.
Usage: simulated_people.py <0 full, 1 short>"""

from concurrent.futures import ProcessPoolExecutor

from common import *
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu, norm, spearmanr
from sklearn.mixture import GaussianMixture

c = foot_cells()
f = c[c.celltype.eq("fibroblast") & c.group.isin(ULCER)]
f = f.assign(l=logit(f.topic_0.astype(float).clip(1e-6, 1 - 1e-6)))
g = f.groupby(["patient_id", "gsm"]).l.agg(["mean", "std", "size"]).reset_index()
SDW = g["std"].to_numpy()
NC = g["size"].to_numpy()
pm = g.groupby("patient_id")["mean"].agg(["mean", "size"])
two = g[g.patient_id.isin(pm.index[pm["size"] == 2])].groupby("patient_id")["mean"]
VB = float((two.var(ddof=1)).mean())
VP = max(float(pm["mean"].var(ddof=1)) - VB * float((1 / pm["size"]).mean()), 0.05)
MU = float(pm["mean"].mean())
lo, hi = (f.l[f.topic_0 <= CUT].to_numpy(), f.l[f.topic_0 > CUT].to_numpy())
hw = f.assign(h=f.topic_0 > CUT).groupby(["patient_id", "gsm"]).h.agg(["sum", "size"]).reset_index()
hw["w"] = logit((hw["sum"] + 0.5) / (hw["size"] + 1))
pw = hw.groupby("patient_id").w.agg(["mean", "size"])
VBw = float(hw[hw.patient_id.isin(pw.index[pw["size"] == 2])].groupby("patient_id").w.var(ddof=1).mean())
VPw = max(float(pw["mean"].var(ddof=1)) - VBw * float((1 / pw["size"]).mean()), 0.05)
MUw = float(pw["mean"].mean())
a = c[c.group.isin(ULCER)]
TM = np.log(a.groupby("patient_id")[[f"topic_{k}" for k in range(15)]].mean())
TC = np.cov(TM.T.to_numpy())
TC = 0.7 * TC + 0.3 * np.diag(np.diag(TC))
TL = np.linalg.cholesky(TC)
TMU = TM.mean().to_numpy()
PAR = dict(
    patients=len(pm),
    patients_with_two=len(two),
    logit_mean=MU,
    var_patient=VP,
    var_biopsy=VB,
    sd_within_median=float(np.median(SDW)),
    state_logit_mean=MUw,
    state_var_patient=VPw,
    state_var_biopsy=VBw,
    cells_per_biopsy=NC.tolist(),
    topic_log_sd=np.sqrt(np.diag(TC)).round(3).tolist(),
)


def cohort(r, kind, auc, nb, n1, n0):
    """Returns per-biopsy arrays of cell scores with patient index; group 1 has the higher score."""
    n = n1 + n0
    y = np.r_[np.ones(n1), np.zeros(n0)]
    vp, vb, mu = (VP, VB, MU) if kind == "continuous" else (VPw, VBw, MUw)
    d = np.sqrt(2) * norm.ppf(auc) * np.sqrt(vp + vb / nb)
    p = mu + d * (y - y.mean()) + np.sqrt(vp) * r.standard_normal(n)
    o = []
    for i in range(n):
        for _ in range(nb):
            k = r.integers(len(NC))
            m = int(NC[k])
            z = p[i] + np.sqrt(vb) * r.standard_normal()
            if kind == "continuous":
                s = expit(z + SDW[k] * r.standard_normal(m))
            else:
                h = r.random(m) < expit(z)
                s = expit(np.where(h, r.choice(hi, m), r.choice(lo, m)))
            o.append((i, s))
    return y.astype(bool), o


E11 = np.array([np.isin(np.arange(11), q) for q in itertools.combinations(range(11), 7)])


def perm(y, r):
    return E11 if len(y) == 11 else np.vstack([y] + [r.permutation(y) for _ in range(1999)])


def pat_p(v, y, r):
    H = perm(y, r)
    n1 = y.sum()
    s = H @ v
    d = np.abs(s / n1 - (v.sum() - s) / (len(y) - n1))
    o = abs(v[y].mean() - v[~y].mean())
    return float((d >= o - 1e-12).mean())


def one34(a):
    kind, auc, nb, n1, n0, seed = a
    r = np.random.default_rng([20261226, 34, seed, int(auc * 100), nb, n1, kind == "continuous"])
    y, o = cohort(r, kind, auc, nb, n1, n0)
    M = np.array([s.mean() for _, s in o])
    ix = np.array([i for i, _ in o])
    pt = np.bincount(ix, M) / nb
    cl = np.concatenate([s for i, s in o])
    cy = np.concatenate([np.full(len(s), y[i]) for i, s in o])
    L = TMU + (TL @ r.standard_normal((15, len(y)))).T
    L[:, 0] += np.sqrt(2) * norm.ppf(auc) * np.sqrt(TC[0, 0]) * y
    T = np.exp(L)
    H = perm(y, r)
    n = y.sum()
    R = (H @ T / n) / ((~H) @ T / (len(y) - n))
    ob = T[y].mean(0) / T[~y].mean(0)
    k = int(ob.argmax())
    return dict(
        cells=mannwhitneyu(cl[cy], cl[~cy]).pvalue,
        biopsies=mannwhitneyu(M[y[ix]], M[~y[ix]]).pvalue,
        patients=pat_p(pt, y, r),
        picked=k,
        picked_naive=pat_p(T[:, k], y, r),
        picked_calibrated=float((R.max(1) >= ob[k] - 1e-12).mean()),
    )


def one1(a):
    kind, seed = a
    r = np.random.default_rng([20261226, 1, seed, kind == "continuous"])
    _, o = cohort(r, kind, 0.5, 1, 14, 11)
    S = [s for _, s in o]
    x = np.concatenate(S)
    sub = r.choice(x, min(5000, len(x)), replace=False)[:, None]
    b1, b2 = (GaussianMixture(k, random_state=0, n_init=2).fit(sub).bic(sub) for k in (1, 2))
    gm = GaussianMixture(2, random_state=0).fit(x[:, None])
    cut = float(gm.means_.mean())
    rho = lambda Q: spearmanr([q.mean() for q in Q], [(q > cut).mean() for q in Q])[0]
    ob = rho(S)
    nul = []
    for _ in range(200):
        nul.append(
            rho(
                [
                    expit(
                        logit(np.clip(s, 1e-6, 1 - 1e-6)).mean()
                        + logit(np.clip(s, 1e-6, 1 - 1e-6)).std() * r.standard_normal(len(s))
                    )
                    for s in S
                ]
            )
        )
    return dict(
        kind=kind,
        bic_two=bool(b2 < b1),
        rho=ob,
        null_p95=float(np.quantile(nul, 0.95)),
        null_median=float(np.median(nul)),
        check_state=bool(ob > np.quantile(nul, 0.95)),
    )


if __name__ == "__main__":
    pilot = int(sys.argv[1])
    B, B1 = (8, 4) if pilot else (2000, 500)
    off = 10**6 if pilot else 0
    D = [
        (k, a, nb, *n)
        for k in ("continuous", "two_state")
        for a in (0.5, 0.75, 0.9)
        for nb in (1, 2)
        for n in ((7, 4), (25, 15))
    ]
    print(json.dumps(PAR))
    out = []
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    with ProcessPoolExecutor(12) as ex:
        for d in D:
            q = pd.DataFrame(ex.map(one34, [(*d, s + off) for s in range(B)], chunksize=20))
            s = q < 0.05
            out.append(
                dict(
                    score=d[0],
                    auc=d[1],
                    biopsies=d[2],
                    n1=d[3],
                    n0=d[4],
                    reps=B,
                    **{
                        f"sig_{k}": float(s[k].mean())
                        for k in ("cells", "biopsies", "patients", "picked_naive", "picked_calibrated")
                    },
                    picked_true=float((q.picked == 0).mean()),
                    picked_true_and_naive=float(((q.picked == 0) & s.picked_naive).mean()),
                    picked_true_and_calibrated=float(((q.picked == 0) & s.picked_calibrated).mean()),
                )
            )
        q1 = pd.DataFrame(
            ex.map(one1, [(k, s + off) for k in ("continuous", "two_state") for s in range(B1)], chunksize=4)
        )
    r = pd.DataFrame(out)
    print(r.round(3).to_string())
    g1 = q1.groupby("kind")[["bic_two", "check_state", "rho", "null_median", "null_p95"]].mean()
    print(g1.round(3).to_string())
    if not pilot:
        r.to_csv(RES / "simulated_checks3_4.csv", index=False)
        q1.to_csv(RES / "simulated_check1.csv", index=False)
        save(PAR, "simulated_parameters.json")
