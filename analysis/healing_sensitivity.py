"""Healed against non-healed ulcers under other choices of cells, biopsies, people and scores.

Writes: healing_100_cells (100 random fibroblasts per biopsy, 250 draws), healing_one_biopsy (every choice of one
biopsy per person), healing_leave_one_out, topic_search_ratios_patients, paired_sites (forearm and foot of the same
people) and held_pairs (scores trained without one healed and one non-healed person, all 28 pairs).
"""

import warnings

from common import *
from scipy.optimize import nnls
from sklearn.decomposition import NMF, PCA
from sklearn.preprocessing import StandardScaler

MODULE = ["CHI3L1", "TIMP1", "COL3A1", "DCN", "FN1", "LUM", "COL6A2", "MMP1", "MMP3"]
LABEL = {"M": "Programme mean", "W": "High-state fraction", "F": "Fibroblast fraction"}


def exact(values, healed):
    """Difference in means and exact two-sided p over all relabellings."""
    values = np.asarray(values, float)
    return values[healed].mean() - values[~healed].mean(), exact_mean_diff(values[healed], values[~healed])


def summarise(rows, sensitivity):
    d = pd.DataFrame(rows)
    g = d.groupby("readout")
    s = pd.DataFrame(dict(sensitivity=sensitivity, comparisons=g.size(), difference_mean=g.difference.mean()))
    s["difference_min"], s["difference_max"] = g.difference.min(), g.difference.max()
    s["p_min"], s["p_max"] = g.exact_p.min(), g.exact_p.max()
    s["positive"] = g.difference.apply(lambda v: int((v > 0).sum()))
    return s.reset_index().merge(d, on="readout")


def specimens(ulcer):
    f = ulcer[ulcer.celltype.eq("fibroblast")]
    g = f.groupby("gsm").topic_0
    t = pd.DataFrame(
        dict(M=g.apply(lambda v: v.to_numpy(float).mean()), W=g.apply(lambda v: (v > CUT).mean()))
    )
    t["F"] = g.size() / ulcer.groupby("gsm").size()
    t["patient"] = ulcer.groupby("gsm").patient_id.first()
    t["healed"] = ulcer.groupby("gsm").group.first().eq("DFU-H")
    return t.sort_index()


def equal_cells(ulcer, draws=250, n=100):
    """The same number of fibroblasts from every biopsy; biopsies of a person count equally."""
    f = ulcer[ulcer.celltype.eq("fibroblast")]
    values = {s: v.to_numpy(float) for s, v in f.groupby("gsm").topic_0}
    t, r, rows = specimens(ulcer), np.random.default_rng(29), []
    for draw in range(draws):
        for s in t.index:
            x = r.choice(values[s], n, replace=False)
            t.loc[s, ["M", "W"]] = x.mean(), (x > CUT).mean()
        p = t.groupby("patient")[["M", "W"]].mean()
        healed = t.groupby("patient").healed.first().to_numpy()
        for k in "MW":
            d, q = exact(p[k], healed)
            rows.append(dict(readout=LABEL[k], draw=draw, difference=d, exact_p=q))
    summarise(rows, "Equal 100 cells per specimen").to_csv(RES / "healing_100_cells.csv", index=False)


def one_biopsy(ulcer):
    t, rows = specimens(ulcer), []
    for i, choice in enumerate(itertools.product(*[list(b.index) for _, b in t.groupby("patient")])):
        b = t.loc[list(choice)]
        for k in "MWF":
            d, q = exact(b[k], b.healed.to_numpy())
            rows.append(dict(readout=LABEL[k], choice=i, difference=d, exact_p=q, specimens="|".join(choice)))
    summarise(rows, "One specimen per patient").to_csv(RES / "healing_one_biopsy.csv", index=False)


def per_person(ulcer):
    f = ulcer[ulcer.celltype.eq("fibroblast")]
    g = f.groupby("patient_id").topic_0
    t = pd.DataFrame({"Fibroblast mean": g.apply(lambda v: v.to_numpy(float).mean())})
    t["High-state fraction"] = g.apply(lambda v: (v > CUT).mean())
    t["Fibroblast composition"] = g.size() / ulcer.groupby("patient_id").size()
    return t, ulcer.groupby("patient_id").group.first().eq("DFU-H").to_numpy()


def leave_one_out(ulcer):
    t, healed = per_person(ulcer)
    rows = []
    for k in t:
        for i in range(len(t)):
            d, q = exact(np.delete(t[k].to_numpy(), i), np.delete(healed, i))
            rows.append(dict(omitted=f"Patient {i + 1:02d}", readout=k, difference=d, exact_p=q))
    pd.DataFrame(rows).to_csv(RES / "healing_leave_one_out.csv", index=False)


def search_ratios(ulcer):
    """Largest healed / non-healed ratio over 15 topics under every label exchange, one value per person."""
    v = np.stack([b[TOPICS].to_numpy(float).mean(0) for _, b in ulcer.groupby("patient_id")])
    healed, rows = per_person(ulcer)[1], []
    for i, pick in enumerate(itertools.combinations(range(len(v)), int(healed.sum()))):
        h = np.isin(np.arange(len(v)), pick)
        q = v[h].mean(0) / v[~h].mean(0)
        rows.append(
            dict(
                readout="S",
                allocation=i,
                max_ratio=q.max(),
                topic0_ratio=q[0],
                observed=bool((h == healed).all()),
            )
        )
    pd.DataFrame(rows).to_csv(RES / "topic_search_ratios_patients.csv", index=False)


def pooled_lineages(c):
    """Lineage gate with marker means and deviations taken over foot and forearm cells together."""
    import tarfile

    ref = load_marker_reference()
    out = np.zeros((len(c), len(ref["marker_genes"])), dtype=np.float32)
    with tarfile.open(FOOT_TAR) as tar:
        files = {re.search(r"GSM\d+", m.name).group(): m for m in tar.getmembers() if m.isfile()}
        for gsm, i in c.groupby("gsm").indices.items():
            if (WORK / f"counts/{gsm}.npz").exists():
                X, genes = raw(gsm)
            else:
                X, genes, _, _ = read_count_member(tar.extractfile(files[gsm]).read())
            rows = X[c.raw_row_0.to_numpy()[i]]
            size = np.asarray(rows.sum(1)).ravel().astype(np.float32)
            out[i] = np.log1p(
                align_panel(rows, genes, ref["marker_genes"])[0].toarray() * (1e4 / size)[:, None]
            )
    z = (out - out.mean(0)) / np.where(out.std(0) == 0, 1, out.std(0))
    at = {g: k for k, g in enumerate(ref["marker_genes"])}
    score = [z[:, [at[g] for g in ref["markers_by_lineage"][k]]].mean(1) for k in ref["lineages"]]
    return np.array(ref["lineages"])[np.argmax(score, 0)]


def paired_sites():
    c = all_cells()
    c["lineage"] = pooled_lineages(c)
    c = c[c.patient_id.map(c.groupby("patient_id").tissue_site.nunique()).eq(2)]
    rows = []
    for name, d in (("All cells", c), ("Fibroblasts", c[c.lineage.eq("fibroblast")])):
        for site in ("forearm", "foot"):
            for p, v in d[d.tissue_site.eq(site)].groupby("patient_id").topic_0:
                rows.append(
                    dict(patient=p, site=site.capitalize(), readout=name, value=v.to_numpy(float).mean())
                )
    pd.DataFrame(rows).to_csv(RES / "paired_sites.csv", index=False)


def pick(train, y, standardized=False):
    """Component with the largest difference between the training groups, and its direction."""
    d = train[y].mean(0) - train[~y].mean(0)
    if standardized:
        s = train.std(0, ddof=1)
        d = np.divide(d, s, out=np.zeros_like(d), where=s > 0)
    k = int(np.abs(d).argmax())
    return k, 1 if d[k] >= 0 else -1


def held_pairs(ulcer):
    """Four scores fitted without a pair of people; the pair is a win if the healed person scores higher."""
    counts, meta = panel_counts(ulcer)
    share = library_normalize(counts).astype(np.float64)
    people_ = sorted(meta.patient_id.unique())
    rows_of = [np.flatnonzero(meta.patient_id.eq(p)) for p in people_]
    X = np.vstack([np.asarray(share[i].mean(axis=0)).ravel() for i in rows_of])
    topic = np.array([meta.topic_0.to_numpy(float)[i].mean() for i in rows_of])
    y = np.array([meta.group.iloc[i[0]] == "DFU-H" for i in rows_of])
    module = pd.Index(PANEL).get_indexer(MODULE)
    out = []
    pairs = itertools.product(np.flatnonzero(y), np.flatnonzero(~y))
    for fold, held in enumerate(pairs):
        held, tr = list(held), np.setdiff1d(np.arange(len(y)), held)
        yt, scores = y[tr], {}
        s = 1 if topic[tr][yt].mean() >= topic[tr][~yt].mean() else -1
        scores["Fibroblast\ntopic"] = (0, s, s * topic[held])
        mean, sd = X[tr][:, module].mean(0), X[tr][:, module].std(0, ddof=1)
        z = ((X[:, module] - mean) / np.where(sd == 0, 1, sd)).mean(1)
        s = 1 if z[tr][yt].mean() >= z[tr][~yt].mean() else -1
        scores["Module"] = (-1, s, s * z[held])
        scale = StandardScaler().fit(X[tr])
        pca = PCA(n_components=5, svd_solver="full", random_state=0).fit(scale.transform(X[tr]))
        w = pca.transform(scale.transform(X))
        k, s = pick(w[tr], yt)
        scores["PCA"] = (k, s, s * w[held, k])
        nmf = NMF(n_components=5, init="nndsvda", random_state=0, max_iter=10000, tol=1e-4).fit(X[tr])
        basis = nmf.components_ / np.linalg.norm(nmf.components_, axis=1, keepdims=True)
        w = np.vstack([nnls(basis.T, row, maxiter=1000)[0] for row in X])
        k, s = pick(w[tr], yt, standardized=True)
        scores["NMF"] = (k, s, s * w[held, k])
        for name, (k, s, (a, b)) in scores.items():
            out.append(
                dict(
                    fold=fold,
                    method=name,
                    held_healed_id=people_[held[0]],
                    held_nonhealed_id=people_[held[1]],
                    training_ids="|".join(people_[i] for i in tr),
                    healed_score=a,
                    nonhealed_score=b,
                    credit="Win" if a > b else "Tie" if a == b else "Loss",
                    component=k,
                    orientation=s,
                )
            )
    d = pd.DataFrame(out)
    d.to_csv(RES / "held_pairs.csv", index=False)
    n = d.groupby("method", sort=False).credit.value_counts().unstack(fill_value=0)
    n = n.reindex(columns=["Win", "Tie", "Loss"], fill_value=0)
    credit = n.Win + 0.5 * n.Tie
    t = pd.DataFrame(
        dict(value=credit / 28, pair_credit=credit, pairs=28, wins=n.Win, ties=n.Tie, losses=n.Loss)
    )
    t.rename_axis("label").reset_index().to_csv(RES / "held_pairs_summary.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ulcers = discovery_cells()
    ulcers = ulcers[ulcers.group.isin(ULCER)].reset_index(drop=True)
    leave_one_out(ulcers)
    one_biopsy(ulcers)
    equal_cells(ulcers)
    search_ratios(ulcers)
    paired_sites()
    held_pairs(ulcers)
