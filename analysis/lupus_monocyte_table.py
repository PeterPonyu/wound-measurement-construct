"""Table for classical monocytes."""

from common import *
from scipy.stats import mannwhitneyu

F = WORK / "lupus_cM_fits"
rows = []
for s in range(3):
    x = json.loads((F / f"all_{s}.json").read_text())
    M, W, g = x["readout"]["M"], x["readout"]["W"], x["gene_sets"]
    v = x["variance_share"]
    i = g["INTERFERON_ALPHA_RESPONSE"]
    p = pd.read_csv(F / f"all_{s}_people.csv")
    u = mannwhitneyu(p.M[p.sle], p.M[~p.sle])
    assert (
        len(p) == 96
        and abs(u.pvalue - M["p_rank"]) < 1e-9
        and abs(p.M[p.sle].mean() / p.M[~p.sle].mean() - x["ratio"]) < 1e-3
    )
    rows.append(
        dict(
            seed=s,
            topic=x["topic"],
            ratio=x["ratio"],
            null_ratio=x["median_best_ratio"],
            p_search=x["p_search"],
            M_lupus=M["sle"],
            M_control=M["control"],
            diff=M["diff"],
            lo=M["diff_ci"][0],
            hi=M["diff_ci"][1],
            auc=M["auc"],
            auc_lo=M["auc_ci"][0],
            auc_hi=M["auc_ci"][1],
            p_mean=M["p_mean"],
            p_rank=M["p_rank"],
            W_auc=W["auc"],
            W_p=W["p_mean"],
            share_own=v["own"]["prevalence"],
            share_min=min(e["prevalence"] for e in v.values()),
            share_max=max(e["prevalence"] for e in v.values()),
            rho=x["rho"],
            rho_null_median=x["rho_null_median"],
            rho_null95=x["rho_null_p95"],
            n_high=x["n_high"],
            ifna_genes=i["n_genes"],
            ifna_share=i["share"],
            ifna_null=i["matched_median"],
            ifna_p=i["p"],
            ifng_p=g["INTERFERON_GAMMA_RESPONSE"]["p"],
            infl_p=g["INFLAMMATORY_RESPONSE"]["p"],
            power_7v4=x["power_7v4"]["true_groups"],
            controls_only=x["power_7v4"]["controls_only"],
            decoder=" ".join(x["top12_decoder"]),
            attribution=" ".join(x["top12_attribution"]),
            ratios=" ".join(map(str, x["ratios"][:4])),
        )
    )
d = pd.DataFrame(rows)
d.to_csv(RES / "lupus_monocytes.csv", index=False)
print(d.round(5).T.to_string())
