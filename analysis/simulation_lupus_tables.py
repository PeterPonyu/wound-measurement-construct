"""Tables for the count simulation and for whole lupus blood."""

from common import *

S = [json.loads(p.read_text()) for p in sorted((WORK / "sim").glob("[ct]*.json"))]
d = pd.DataFrame(S)
print("simulation fits", len(d), "of 20")
d.to_csv(RES / "simulated_check2.csv", index=False)
print(
    d.groupby(["drivers", "kind"])[
        ["rho_true", "decoder_drivers", "attribution_drivers", "decoder_constant", "attribution_constant"]
    ]
    .agg(["mean", "min", "max"])
    .round(2)
    .T.unstack()
    .to_string()
)
L = [json.loads(p.read_text()) for p in sorted((WORK / "lupus_fits").glob("*.json"))]
rows = []
for x in L:
    M, W, s = x["readout"]["M"], x["readout"]["W"], x["gene_sets"]
    v = [e["prevalence"] for e in x["variance_share"].values()]
    rows.append(
        dict(
            kind=x["kind"],
            seed=x["seed"],
            topic=x["topic"],
            ratio=x["ratio"],
            null_ratio=x["median_best_ratio"],
            p_search=x["p_search"],
            people=x["readable_people"],
            M_diff=M["diff"],
            M_lo=M["diff_ci"][0],
            M_hi=M["diff_ci"][1],
            M_auc=M["auc"],
            M_p_rank=M["p_rank"],
            M_p_mean=M["p_mean"],
            W_auc=W["auc"],
            W_p_rank=W["p_rank"],
            share_own=x["variance_share"]["own"]["prevalence"],
            share_min=min(v),
            share_max=max(v),
            rho=x["rho"],
            rho_null95=x["rho_null_p95"],
            ifna_share=s["INTERFERON_ALPHA_RESPONSE"]["share"],
            ifna_null=s["INTERFERON_ALPHA_RESPONSE"]["matched_median"],
            ifna_p=s["INTERFERON_ALPHA_RESPONSE"]["p"],
            infl_p=s["INFLAMMATORY_RESPONSE"]["p"],
            power=(x["power_7v4"] or {}).get("true_groups"),
            false_pos=(x["power_7v4"] or {}).get("controls_only"),
            decoder=" ".join(x["top12_decoder"]),
            attribution=" ".join(x["top12_attribution"]),
        )
    )
r = pd.DataFrame(rows)
r.to_csv(RES / "lupus_blood.csv", index=False)
print("lupus fits", len(r), "of 8")
print(r.round(4).T.to_string())
a = r[r.kind.eq("all")]
for x in L:
    print(x["kind"], x["seed"], "ratios", x["ratios"][:4], "loading", x["loading_by_type"])
