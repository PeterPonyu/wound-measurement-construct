"""Fifteen refits with 10, 15 or 20 topics, other seeds, smaller batches, fewer steps or fewer training people.

Usage: capacity_refits.py fit <worker> <workers> [steps] | table
fit: nine fits on all discovery cells (10, 15 and 20 topics, seeds 0 to 2, batches of 256) and six fits without four
people (15 topics, batches of 128, 20,000 or 40,000 steps, the same genes or genes chosen in the training people).
Weights go to work/capacity.
table: capacity_refits, refit_topic_matches, refit_ranges and density_models. The densities ask whether a mixture of
two fixed components or a shifted continuous shape predicts the held-out half of a biopsy better.
"""

import warnings

from common import *
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar

OUT = WORK / "capacity"
HELD = [f"NCOMMS2022_S{k:02d}" for k in (2, 4, 7, 11)]
GRID = [
    dict(fit=f"grid_K{k}_s{s}", K=k, seed=s, steps=40000, batch=256, set="all")
    for k in (10, 15, 20)
    for s in range(3)
]
PART = [("inherited", 20), ("inherited", 40), ("training", 20)]
DIAG = [
    dict(fit=f"diag_topic-{p}_{n}k_s{s}", K=15, seed=s, steps=1000 * n, batch=128, set=p)
    for p, n in PART
    for s in (0, 1)
]


def run(worker, workers, steps=None):
    OUT.mkdir(exist_ok=True)
    cells = discovery_cells()
    counts, genes = discovery_counts()
    train = np.flatnonzero(~cells.patient_id.isin(HELD))
    for f in (GRID + DIAG)[worker::workers]:
        if f["set"] == "training":
            ix, panel = select_genes(counts, genes, train)
        else:
            ix, panel = pd.Index(genes).get_indexer(PANEL), PANEL
        X = to_gpu(library_normalize(counts[:, ix]))
        m, trace = fit(
            X if f["set"] == "all" else X[train], f["K"], f["seed"], steps or f["steps"], f["batch"]
        )
        np.savez_compressed(
            OUT / f"{f['fit']}.npz", theta=theta(m, X), beta=beta(m).astype(np.float32), panel=panel
        )
        print(f["fit"], round(trace[-1], 4), flush=True)
        del X, m


# ---------------------------------------------------------------- densities on the logit scale
MODELS = ("C1", "C2", "M1", "M2", "H1")
PAIRS = (("M1", "C1"), ("M2", "C2"), ("M1", "C2"), ("H1", "C1"), ("M1", "H1"))
TINY, TAIL = 1e-300, 1e-6


def logit(v):
    v = np.clip(np.asarray(v, float), 1e-7, 1 - 1e-7)
    return np.log(v / (1 - v))


def kde(x, grid, w=None, support=None):
    """Weighted kernel density on an even grid, with a small uniform part."""
    w = np.ones_like(x) if w is None else w
    w = w / w.sum()
    mean = (w * x).sum()
    sd, dx = np.sqrt((w * (x - mean) ** 2).sum()), grid[1] - grid[0]
    bandwidth = max(1.06 * sd * (1 / (w**2).sum()) ** -0.2, dx)
    pos = (x - grid[0]) / dx
    left = np.clip(np.floor(pos).astype(int), 0, len(grid) - 2)
    part = np.clip(pos - left, 0, 1)
    mass = np.bincount(left, w * (1 - part), len(grid)) + np.bincount(left + 1, w * part, len(grid))
    d = gaussian_filter1d(mass, bandwidth / dx, mode="constant")
    if support is not None:
        d[~((grid > support[0]) & (grid <= support[1]))] = 0
    d = np.maximum(d, TINY)
    return (1 - 1e-6) * d / np.trapezoid(d, grid) + 1e-6 / (grid[-1] - grid[0])


def log_density(d, grid, x):
    """Log density inside the grid, exponential tails outside."""
    inside = np.log1p(-TAIL) + np.log(np.maximum(np.interp(x, grid, d), TINY))
    scale = (grid[-1] - grid[0]) / 8
    tail = np.log(TAIL / (2 * scale)) - np.maximum(grid[0] - x, x - grid[-1]) / scale
    return np.where((x < grid[0]) | (x > grid[-1]), tail, inside)


def shapes(groups, grid):
    """One centred shape, two mixture components, and the cells below and above the midpoint."""
    from sklearn.mixture import GaussianMixture

    x = np.concatenate(groups)
    g = GaussianMixture(n_components=2, random_state=0).fit(x[:, None])
    r, o, cut = g.predict_proba(x[:, None]), np.argsort(g.means_.ravel()), float(np.mean(g.means_.ravel()))
    return dict(
        shape=kde(np.concatenate([v - np.median(v) for v in groups]), grid),
        low=kde(x, grid, r[:, o[0]] + 1e-12),
        high=kde(x, grid, r[:, o[1]] + 1e-12),
        below=kde(x[x <= cut], grid, support=(-np.inf, cut)),
        above=kde(x[x > cut], grid, support=(cut, np.inf)),
        cut=cut,
    )


def held_out(fit_, held, s, grid):
    """Mean log density of the held half under each model fitted to the other half.

    C1 shift of the shape, C2 shift and scale, M1 weight of the components, M2 weight and shift, H1 share above the cut.
    """
    lp = lambda k, x: log_density(s[k], grid, x)
    mix = lambda w, a, b: np.logaddexp(np.log1p(-w) + a, np.log(w) + b)
    out, centre = {}, np.median(fit_)
    at = centre + np.linspace(-3, 3, 121)
    best = at[lp("shape", fit_[None] - at[:, None]).sum(1).argmax()]
    limits = (best - 0.05, best + 0.05)
    shift = minimize_scalar(lambda m: -lp("shape", fit_ - m).sum(), bounds=limits, method="bounded").x
    out["C1"] = lp("shape", held - shift).mean()
    at, scale = centre + np.linspace(-3, 3, 61), np.exp(np.linspace(-1.2, 1.2, 25))
    z = (fit_[None, None] - at[:, None, None]) / scale[None, :, None]
    q = (lp("shape", z) - np.log(scale)[None, :, None]).sum(2)
    i, j = np.unravel_index(q.argmax(), q.shape)
    out["C2"] = (lp("shape", (held - at[i]) / scale[j]) - np.log(scale[j])).mean()
    a, b = lp("low", fit_), lp("high", fit_)
    w = minimize_scalar(lambda v: -mix(v, a, b).sum(), bounds=(1e-6, 1 - 1e-6), method="bounded").x
    out["M1"] = mix(w, lp("low", held), lp("high", held)).mean()
    at, ws = np.linspace(-1.5, 1.5, 31), np.linspace(0.005, 0.995, 67)
    a, b = (lp(k, fit_[None] - at[:, None])[:, None] for k in ("low", "high"))
    q = np.logaddexp(np.log1p(-ws)[None, :, None] + a, np.log(ws)[None, :, None] + b).sum(2)
    i, j = np.unravel_index(q.argmax(), q.shape)
    out["M2"] = mix(ws[j], lp("low", held - at[i]), lp("high", held - at[i])).mean()
    w = np.clip((fit_ > s["cut"]).mean(), 1e-4, 1 - 1e-4)
    out["H1"] = mix(w, lp("below", held), lp("above", held)).mean()
    return out


def densities(values, gsm, person, seed=0, splits=10, cap=4000):
    """Differences in held-out log density per person; shapes come from the other people."""
    x, cells = logit(values), {}
    for s in sorted(set(gsm)):
        v = x[gsm == s]
        if len(v) > cap:
            r = np.random.default_rng(derive_seed("semantics-cap", seed, s))
            v = v[r.choice(np.arange(len(v)), cap, replace=False)]
        cells[s] = v
    owner, rows = dict(zip(gsm, person)), []
    for p in sorted(set(person)):
        train = [cells[s] for s in cells if owner[s] != p]
        pooled = np.concatenate(train)
        origin, span = np.median(pooled), np.ptp(pooled)
        grid = np.linspace(-(1.1 * span + 1), 1.1 * span + 1, 6001)
        shape = shapes([v - origin for v in train], grid)
        for s in (s for s in cells if owner[s] == p):
            v, total = cells[s] - origin, dict.fromkeys(MODELS, 0.0)
            zero = np.log1p(-1e-4)  # no loading is exactly zero
            for k in range(splits):
                o = np.random.default_rng(derive_seed("semantics-split", seed, s, k)).permutation(len(v))
                a, b = o[: len(v) // 2], o[len(v) // 2 :]
                for f, h in ((a, b), (b, a)):
                    for m, q in held_out(v[f], v[h], shape, grid).items():
                        total[m] += (q + zero) / (2 * splits)
            rows.append(dict(patient_id=p) | {f"{a}_vs_{b}": total[a] - total[b] for a, b in PAIRS})
    return pd.DataFrame(rows).groupby("patient_id").mean()


def density_job(args):
    f, values, gsm, person, group = args
    d = densities(values, gsm, person, seed=f["seed"]).reset_index()
    d = d.melt("patient_id", var_name="comparison", value_name="difference_nats_per_cell")
    d.insert(0, "seed", f["seed"])
    d.insert(0, "K", f["K"])
    d.insert(3, "group", d.patient_id.map(group))
    return d


def table():
    from concurrent.futures import ProcessPoolExecutor

    cells = discovery_cells()
    fib = cells.celltype.eq("fibroblast").to_numpy()
    people_ = cells.groupby("patient_id").group.first()
    ulcer, healed = cells.group.isin(ULCER).to_numpy(), people_[people_.isin(ULCER)].eq("DFU-H").to_numpy()
    pid = cells.patient_id
    picks = np.array(list(itertools.combinations(range(len(healed)), int(healed.sum()))))
    H = np.zeros((len(picks), len(healed)))
    np.put_along_axis(H, picks, 1, 1)
    refits, matches, ranges, jobs = [], [], [], []
    frozen = dict(fit="frozen", K=15, seed=np.nan)
    for f in [frozen] + GRID + DIAG:
        if f is frozen:
            T, k, r, cut, kind = cells[TOPICS].to_numpy(float), 0, 1.0, CUT, "frozen_discovery_fit"
        else:
            z = np.load(OUT / f"{f['fit']}.npz")
            T, B, panel = z["theta"].astype(float), z["beta"], z["panel"].astype(str)
            k, r, _, _ = match0(B, panel)
            use = fib if f["set"] == "all" else fib & ~pid.isin(HELD).to_numpy()
            cut = gmm_midpoint(T[use, k])
            kind = "grid_batch256_40k" if f["set"] == "all" else f"diagnostic_topic-{f['set']}_batch128"
        t, row = (
            T[:, k],
            dict(
                fit=f["fit"], kind=kind, K=f["K"], seed=f["seed"], matched_topic=k, decoder_match_r=r, cut=cut
            ),
        )
        s = pd.Series(t)
        for name, v in (
            ("S", s[ulcer].groupby(pid[ulcer]).mean()),
            ("M", s[ulcer & fib].groupby(pid[ulcer & fib]).mean()),
            ("W", (s > cut)[ulcer & fib].groupby(pid[ulcer & fib]).mean()),
        ):
            v = v.to_numpy()
            d = H @ v / H.sum(1) - (1 - H) @ v / (1 - H).sum(1)
            o = v[healed].mean() - v[~healed].mean()
            row |= {
                f"{name}_healed": v[healed].mean(),
                f"{name}_nonhealed": v[~healed].mean(),
                f"{name}_diff": o,
            }
            row |= {f"{name}_p_exact": (np.abs(d) >= abs(o) - 1e-12).mean()}
            row |= {f"{name}_rank_of_obs_among_330": 1 + int((d > o + 1e-12).sum())}
        refits.append(row)
        if f is frozen or f["set"] != "all":
            continue
        R, pair = match_topics(BETA, B)
        top = np.sort(R, 1)
        for j in range(15):
            matches.append(
                dict(
                    K=f["K"],
                    seed=f["seed"],
                    row_kind="reference_topic",
                    reference_topic=j,
                    new_topic=pair.get(j),
                    assigned_correlation=R[j, pair[j]] if j in pair else None,
                    rowwise_best_topic=int(R[j].argmax()),
                    rowwise_best_correlation=top[j, -1],
                    best_minus_second=top[j, -1] - top[j, -2],
                    fit=f"K{f['K']} / {f['seed']}",
                )
            )
        g = pd.DataFrame(dict(patient_id=pid[fib], gsm=cells.gsm[fib], mean=t[fib], above=t[fib] > cut))
        g = g.groupby(["patient_id", "gsm"])[["mean", "above"]].mean().groupby("patient_id").mean()
        ranges.append(g.assign(K=f["K"]).reset_index())
        jobs.append((f, t[fib], cells.gsm.to_numpy()[fib], pid.to_numpy()[fib], people_))
    pd.DataFrame(refits).to_csv(RES / "capacity_refits.csv", index=False)
    pd.DataFrame(matches).to_csv(RES / "refit_topic_matches.csv", index=False)
    d = pd.concat(ranges).melt(["K", "patient_id"], ["mean", "above"], "metric")
    d["metric"] = d.metric.map({"mean": "Mean loading", "above": "Fraction above cut"})
    d.insert(2, "readout_scope", "fibroblast_only")
    g = d.groupby(["K", "patient_id", "readout_scope", "metric"], sort=False).value
    d = pd.DataFrame(dict(min_over_available_seeds=g.min(), max_over_available_seeds=g.max()))
    d["range_over_available_seeds"] = d.max_over_available_seeds - d.min_over_available_seeds
    d = d.sort_index(level=["K", "patient_id"], sort_remaining=False, kind="stable")
    d.reset_index().to_csv(RES / "refit_ranges.csv", index=False)
    with ProcessPoolExecutor(min(9, os.cpu_count())) as ex:
        d = pd.concat(ex.map(density_job, jobs))
    d.to_csv(RES / "density_models.csv", index=False)
    print(pd.DataFrame(refits)[["fit", "decoder_match_r", "cut", "M_diff", "M_p_exact"]].round(4).to_string())


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "fit":
        run(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        table()
