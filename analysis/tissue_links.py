"""Acute wounds and plasma cells, RNA carry-over, lineages, all topics and shared response genes.
Usage: tissue_links.py acute | carryover | lineages | topics | shared | limits"""

import re

from common import *
from scipy.stats import hypergeom, rankdata, spearmanr

which = sys.argv[1]
rng = np.random.default_rng(20261226)
if which == "acute":
    a = pd.read_parquet(RES / "acute_cells.parquet")
    g = a.groupby(["donor", "condition"])
    f = a[a.author_main.eq("Fibroblast")].groupby(["donor", "condition"]).topic_0
    t = pd.DataFrame(
        dict(
            cells=g.size(),
            fibroblasts=f.size(),
            M=f.mean(),
            W=f.apply(lambda v: (v > CUT).mean()),
            plasma_b=g.author_sub.apply(lambda s: s.astype(str).eq("Plasma_Bcell").mean()),
            plasma_b_gate=g.frozen_gate.apply(lambda s: s.eq("b_plasma").mean()),
            lymphoid=g.author_main.apply(lambda s: s.eq("Lymphoid").mean()),
            myeloid=g.author_main.apply(lambda s: s.eq("Myeloid").mean()),
        )
    ).reset_index()
    t.to_csv(RES / "acute_plasma_cells.csv", index=False)
    print(t.round(4).to_string())
if which == "carryover":
    c = foot_cells()
    m = frozen_model()
    ref = c.celltype.isin(["b_plasma", "fibroblast"])
    X, k = panel_counts(c[ref])
    P = X.multiply(1 / np.asarray(X.sum(1)).ravel()[:, None]).tocsr()
    fb = k.celltype.eq("fibroblast").to_numpy()
    bp = np.asarray(P[~fb].mean(0)).ravel()
    lo = np.asarray(P[fb & (k.topic_0 <= CUT).to_numpy()].mean(0)).ravel()
    ig_ = np.array(
        [
            bool(re.match(r"IG[HKL][VDJCMGAE]", g))
            or g
            in {
                "JCHAIN",
                "MZB1",
                "CD79A",
                "CD79B",
                "MS4A1",
                "DERL3",
                "TNFRSF17",
                "POU2AF1",
                "CD19",
                "PIM2",
                "XBP1",
                "SDC1",
            }
            for g in PANEL
        ]
    )
    broad = np.zeros(len(PANEL), bool)
    r = (bp + 1e-6) / (lo + 1e-6)
    broad[np.argsort(-r)[:200]] = True
    print("ig genes", ig_.sum(), "broad", broad.sum(), PANEL[broad][:40])
    igl = k.assign(igs=np.asarray(P[:, ig_].sum(1)).ravel())
    F0, kf = P[fb], k[fb].reset_index(drop=True)
    out = kf[["patient_id", "gsm", "group"]].copy()
    out["frozen"] = kf.topic_0.to_numpy()
    out["ig_share"] = np.asarray(F0[:, ig_].sum(1)).ravel()
    for nm, z in (
        ("base", np.zeros(len(PANEL), bool)),
        ("no immunoglobulin or B/plasma markers", ig_),
        ("no 200 genes enriched in B/plasma cells", broad),
    ):
        D = F0.toarray()
        D[:, z] = 0
        D /= D.sum(1, keepdims=True)
        out[nm] = theta(m, torch.tensor(D, dtype=torch.float32, device=DEV))[:, 0]
    print("replay error", np.abs(out.frozen - out.base).max())
    b = pd.read_csv(RES / "composition_people.csv").set_index("patient_id").B_plasma
    rows = []
    for nm in out.columns[5:]:
        t = people(out, nm)
        u = t.group.isin(ULCER)
        q = b[t.patient_id].to_numpy()
        s = dict(
            input=nm,
            rho_plasma_all=spearmanr(t.M, q)[0],
            rho_plasma_ulcer=spearmanr(t.M[u], q[u])[0],
            rho_with_frozen=spearmanr(t.M, people(out, "frozen").M)[0],
            mean_above_cut_change=float((out[nm] - out.frozen)[out.frozen > CUT].mean()),
            above_cut_kept=float((out[nm] > CUT)[out.frozen > CUT].mean()),
        )
        for r_ in group_contrasts(t, ("M",)).itertuples():
            s[f"auc_{r_.contrast}"] = r_.auc
            s[f"p_{r_.contrast}"] = r_.p_rank
        rows.append(s)
    people(out, "base")[["patient_id", "group", "M"]].rename(columns={"M": "base"}).assign(
        removed=people(out, "no 200 genes enriched in B/plasma cells").M
    ).to_csv(RES / "carryover_people.csv", index=False)
    d = pd.DataFrame(rows)
    d["ig_genes"] = [0, int(ig_.sum()), 200]
    d.to_csv(RES / "carryover.csv", index=False)
    print(d.T.to_string())
    h = out.frozen > CUT
    print("IG share in fibroblasts above/below", out.ig_share[h].mean(), out.ig_share[~h].mean())
if which == "lineages":
    c = foot_cells()
    n = (
        c[~c.celltype.eq("fibroblast")]
        .groupby(["patient_id", "group"])
        .celltype.value_counts(normalize=True)
        .unstack()
        .fillna(0)
    )
    M = c[c.celltype.eq("fibroblast")].groupby(["patient_id", "group"]).topic_0.mean().loc[n.index]
    g = n.index.get_level_values("group")
    u = np.isin(g, ULCER)
    rows = []
    for nm, s in (("26 people", np.ones(len(M), bool)), ("11 ulcer patients", u), ("15 intact donors", ~u)):
        R = np.apply_along_axis(rankdata, 0, n[s].to_numpy())
        R = (R - R.mean(0)) / R.std(0)
        y = rankdata(M[s])
        y = (y - y.mean()) / y.std()
        o = R.T @ y / len(y)
        Y = np.stack([rng.permutation(y) for _ in range(100000)])
        N = np.abs(Y @ R / len(y))
        mx = N.max(1)
        for i, l in enumerate(n.columns):
            rows.append(
                dict(
                    people=nm,
                    lineage=l,
                    rho=o[i],
                    p=float((N[:, i] >= abs(o[i]) - 1e-12).mean()),
                    p_over_lineages=float((mx >= abs(o[i]) - 1e-12).mean()),
                )
            )
    # ulcer status held fixed: permute within status
    R = np.apply_along_axis(rankdata, 0, n.to_numpy())
    y = rankdata(M).astype(float)
    res = lambda v: v - np.where(u, v[u].mean(), v[~u].mean())
    Rr = np.apply_along_axis(res, 0, R)
    yr = res(y)
    den = np.sqrt((Rr**2).sum(0) * (yr**2).sum())
    o = Rr.T @ yr / den
    Y = np.empty((100000, len(y)))
    iu, ii = np.flatnonzero(u), np.flatnonzero(~u)
    for b in range(100000):
        Y[b, iu] = yr[rng.permutation(iu)]
        Y[b, ii] = yr[rng.permutation(ii)]
    N = np.abs(Y @ Rr / den)
    mx = N.max(1)
    for i, l in enumerate(n.columns):
        rows.append(
            dict(
                people="26 people, ulcer status held fixed",
                lineage=l,
                rho=o[i],
                p=float((N[:, i] >= abs(o[i]) - 1e-12).mean()),
                p_over_lineages=float((mx >= abs(o[i]) - 1e-12).mean()),
            )
        )
    d = pd.DataFrame(rows)
    d.to_csv(RES / "lineage_links.csv", index=False)
    n.reset_index().assign(M=M.to_numpy()).to_csv(RES / "lineage_shares.csv", index=False)
    print(d.pivot(index="lineage", columns="people", values=["rho", "p_over_lineages"]).round(3).to_string())
if which == "topics":
    c = foot_cells()
    T = [f"topic_{k}" for k in range(15)]
    rows = []
    for cs, q in (("fibroblasts", c[c.celltype.eq("fibroblast")]), ("all cells", c)):
        t = q.groupby(["patient_id", "group"])[T].mean().reset_index()
        for nm, a, b in (
            ("healed v non-healed", ["DFU-H"], ["DFU-NH"]),
            ("ulcer v 15 intact", ULCER, ["H", "DM"]),
            ("ulcer v 6 diabetic intact", ULCER, ["DM"]),
        ):
            s = t[t.group.isin(a + b)]
            y = s.group.isin(a).to_numpy()
            R = np.apply_along_axis(rankdata, 0, s[T].to_numpy())
            n1, n = y.sum(), len(y)
            auc = lambda S: (S - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
            o = auc(y @ R)
            H = (
                np.array([np.isin(np.arange(n), z) for z in itertools.combinations(range(n), n1)])
                if comb(n, n1) < 13000
                else np.stack([rng.permutation(y) for _ in range(100000)])
            )
            N = np.abs(auc(H @ R) - 0.5)
            mx = N.max(1)
            X = s[T].to_numpy()
            dm = X[y].mean(0) - X[~y].mean(0)
            sd = X.std(0)
            Nd = np.abs((H @ X) / n1 - ((~H) @ X) / (n - n1)) / sd
            mxd = Nd.max(1)
            for i in range(15):
                rows.append(
                    dict(
                        cells=cs,
                        contrast=nm,
                        topic=i,
                        auc=o[i],
                        p_rank=float((N[:, i] >= abs(o[i] - 0.5) - 1e-12).mean()),
                        p_over_topics=float((mx >= abs(o[i] - 0.5) - 1e-12).mean()),
                        std_diff=dm[i] / sd[i],
                        p_mean=float((Nd[:, i] >= abs(dm[i]) / sd[i] - 1e-12).mean()),
                        p_mean_over_topics=float((mxd >= abs(dm[i]) / sd[i] - 1e-12).mean()),
                    )
                )
    d = pd.DataFrame(rows)
    d["leading_genes"] = d.topic.map({k: ", ".join(PANEL[np.argsort(-BETA[k])[:6]]) for k in range(15)})
    d.to_csv(RES / "all_topics.csv", index=False)
    for (cs, nm), q in d.groupby(["cells", "contrast"]):
        print(cs, nm)
        print(
            q.sort_values("p_rank")
            .head(5)[
                [
                    "topic",
                    "auc",
                    "p_rank",
                    "p_over_topics",
                    "std_diff",
                    "p_mean",
                    "p_mean_over_topics",
                    "leading_genes",
                ]
            ]
            .round(4)
            .to_string()
        )
if which == "shared":
    d = pd.read_csv(RES / "acute_attribution_differences.csv", index_col=0)
    N = len(d)
    top = {k: set(d[k].nlargest(50).index) for k in d.columns}
    u = top["ulcer_minus_intact"]
    D1 = [k for k in d.columns if k.endswith("day1_minus_intact")]
    rows = [
        dict(
            contrast=k,
            shared=len(u & top[k]),
            expected=2500 / N,
            p=float(hypergeom.sf(len(u & top[k]) - 1, N, 50, 50)),
            genes=", ".join(sorted(u & top[k], key=lambda g: -d.ulcer_minus_intact[g])),
        )
        for k in d.columns[1:]
    ]
    al = set.intersection(u, *[top[k] for k in D1])
    acute = set.intersection(*[top[k] for k in D1]) - u
    uo = [g for g in d.ulcer_minus_intact.nlargest(20).index if not any(g in top[k] for k in D1)]
    rows.append(
        dict(
            contrast="all three donors at day 1",
            shared=len(al),
            expected=np.nan,
            p=np.nan,
            genes=", ".join(sorted(al, key=lambda g: -d.ulcer_minus_intact[g])),
        )
    )
    rows.append(dict(contrast="ulcer top 20, in no donor's top 50", shared=len(uo), genes=", ".join(uo)))
    rows.append(
        dict(
            contrast="all three donors at day 1, not in ulcer top 50",
            shared=len(acute),
            genes=", ".join(sorted(acute, key=lambda g: -d.acute_day1_mean_of_donors[g])),
        )
    )
    r = pd.DataFrame(rows)
    r.to_csv(RES / "shared_genes.csv", index=False)
    print(N)
    print(r.to_string())
if which == "limits":  # 95th percentile of the largest |AUC - 0.5| over 15 topics under relabelling
    c = foot_cells()
    T = [f"topic_{k}" for k in range(15)]
    out = []
    for cs, q in (("fibroblasts", c[c.celltype.eq("fibroblast")]), ("all cells", c)):
        t = q.groupby(["patient_id", "group"])[T].mean().reset_index()
        for nm, a, b in (
            ("healed v non-healed", ["DFU-H"], ["DFU-NH"]),
            ("ulcer v 15 intact", ULCER, ["H", "DM"]),
        ):
            s = t[t.group.isin(a + b)]
            y = s.group.isin(a).to_numpy()
            R = np.apply_along_axis(rankdata, 0, s[T].to_numpy())
            n1, n = y.sum(), len(y)
            H = (
                np.array([np.isin(np.arange(n), z) for z in itertools.combinations(range(n), n1)])
                if comb(n, n1) < 13000
                else np.stack([rng.permutation(y) for _ in range(100000)])
            )
            mx = np.abs((H @ R - n1 * (n1 + 1) / 2) / (n1 * (n - n1)) - 0.5).max(1)
            out.append(dict(cells=cs, contrast=nm, limit95=float(np.quantile(mx, 0.95, method="higher"))))
    d = pd.DataFrame(out)
    d.to_csv(RES / "all_topics_limits.csv", index=False)
    print(d)
