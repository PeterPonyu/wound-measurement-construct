"""Tables for the refits, and the readout stratified by library size."""

from common import *
from scipy.stats import spearmanr

F = WORK / "fits"
umi = foot_cells()
umi = umi[umi.celltype.eq("fibroblast")]
med = umi.groupby("patient_id").library_size.median()
disc = set(umi[umi.role.eq("discovery_foot")].patient_id)
# Depth-stratified readout with the frozen model
e = umi.library_size.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
umi["stratum"] = np.searchsorted(e, umi.library_size.to_numpy(), side="right")
s = (
    umi.assign(h=umi.topic_0 > CUT)
    .groupby(["patient_id", "group", "stratum"])
    .agg(M=("topic_0", "mean"), W=("h", "mean"), n=("h", "size"))
    .reset_index()
)
s = s[s.n >= 10]
S = (
    s.groupby(["patient_id", "group"])
    .agg(M=("M", "mean"), W=("W", "mean"), strata=("n", "size"))
    .reset_index()
)
g = group_contrasts(S, mean_p=True)
g.to_csv(RES / "depth_stratified_contrasts.csv", index=False)
raw_ = people(umi)
d = lambda t: spearmanr(*zip(*[(m, med[p]) for p, m in zip(t.patient_id, t.M) if p in disc]))[0]
print(
    "depth-stratified readout: strata per person",
    S.strata.min(),
    "-",
    S.strata.max(),
    "| rho(M, UMI) over 20 people: plain",
    round(d(raw_), 3),
    "stratified",
    round(d(S), 3),
)
print(g[["readout", "contrast", "diff", "auc", "p_rank", "p_mean"]].round(4).to_string())
R = [json.loads(p.read_text()) for p in sorted(F.glob("*.json"))]
rows = []
for r in [x for x in R if x["analysis"] == "choices"]:
    t = pd.DataFrame(r["people"])
    c = group_contrasts(t).set_index(["readout", "contrast"])
    f = lambda k, q, v: c.loc[(k, q), v]
    rows.append(
        dict(
            variant=r["variant"],
            seed=r["seed"],
            match_r=r["match_r"],
            clear_match=r["match_r"] > 0.8,
            cut=r["cut"],
            rho_umi=d(t),
            heal_M=f("M", "healed_vs_not", "diff"),
            heal_M_p=f("M", "healed_vs_not", "p_mean"),
            heal_W=f("W", "healed_vs_not", "diff"),
            heal_W_p=f("W", "healed_vs_not", "p_mean"),
            auc15=f("M", "ulcer_vs_15_intact", "auc"),
            p15=f("M", "ulcer_vs_15_intact", "p_rank"),
            auc6=f("M", "ulcer_vs_6_diabetic", "auc"),
            p6=f("M", "ulcer_vs_6_diabetic", "p_rank"),
            rho_with_frozen=spearmanr(
                t.set_index("patient_id").M, raw_.set_index("patient_id").M.reindex(t.patient_id)
            )[0],
        )
    )
if rows:
    q = pd.DataFrame(rows).sort_values(["variant", "seed"])
    q.to_csv(RES / "refit_contrasts.csv", index=False)
    print("\nmodel choices, fits", len(q), "of 11")
    print(q.round(3).to_string())
A = [x for x in R if x["analysis"] == "unseen"]
print("\nunseen people, fits", len(A), "of 15")
if A:
    P = pd.concat(
        [pd.DataFrame(r["people"]).assign(fold=r["variant"], seed=r["seed"], r=r["match_r"]) for r in A]
    )
    ms = pd.DataFrame(
        [
            dict(
                fold=r["variant"],
                seed=r["seed"],
                match_r=r["match_r"],
                best_r=r["best_r"],
                same_topic=r["topic"] == r["best_topic"],
                cut=r["cut"],
                panel_shared=r["panel_shared"],
                held=" ".join(h[-3:] for h in r["held"]),
            )
            for r in A
        ]
    )
    ms.to_csv(RES / "unseen_people_fits.csv", index=False)
    print(ms.round(3).to_string())
    H = P[~P.train]
    H.to_csv(RES / "unseen_people_all_scores.csv", index=False)
    within = []
    for (f_, s_), b in H.groupby(["fold", "seed"]):
        u, o, dm = b.group.isin(ULCER), b.group.isin(["H", "DM"]), b.group.eq("DM")
        within.append(
            dict(fold=f_, seed=s_, auc_all=exact_mw(b.M[u], b.M[o])[1], auc_dm=exact_mw(b.M[u], b.M[dm])[1])
        )
    within = pd.DataFrame(within)
    within.to_csv(RES / "unseen_people_within_fold.csv", index=False)
    print(
        "AUC within fold, mean over folds, by seed\n",
        within.groupby("seed")[["auc_all", "auc_dm"]].mean().round(3).to_string(),
    )
    if len(A) == 15:
        z = H.groupby(["patient_id", "group", "seed"])[["M", "W"]].mean().reset_index()
        assert len(z) == 78
        t = z.groupby(["patient_id", "group"])[["M", "W"]].mean().reset_index()
        c = group_contrasts(t, mean_p=True).assign(seed="mean of 3")
        c = pd.concat([c] + [group_contrasts(b).assign(seed=str(s_)) for s_, b in z.groupby("seed")])
        c.to_csv(RES / "unseen_people_contrasts.csv", index=False)
        t.to_csv(RES / "unseen_people_scores.csv", index=False)
        print(
            c[
                [
                    "seed",
                    "readout",
                    "contrast",
                    "mean1",
                    "mean2",
                    "diff",
                    "diff_ci",
                    "auc",
                    "auc_ci",
                    "p_rank",
                    "p_mean",
                ]
            ]
            .round(4)
            .to_string()
        )
        print(
            "rho of held-out M with the trained model",
            round(spearmanr(t.M, raw_.set_index("patient_id").M.reindex(t.patient_id))[0], 3),
        )
        x = c[c.seed.eq("mean of 3") & c.readout.eq("M") & c.contrast.eq("ulcer_vs_15_intact")].iloc[0]
