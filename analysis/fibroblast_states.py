"""Attribution of the foot-skin topic in marker genes of the fibroblast states annotated in acute wounds (GSE241132)."""

from common import *

NAMED = ["TIMP1", "CHI3L1"]
means = pd.read_csv(RES / "acute_subtype_means.csv", index_col=0)
P = pd.read_csv(RES / "attribution_genes.csv", index_col=0)
c = foot_cells()
C, m = panel_counts(c[c.celltype.eq("fibroblast")])
U = library_normalize(C)
mean = pd.Series(np.asarray(U.mean(0)).ravel(), PANEL)
det = pd.Series(np.asarray((C > 0).mean(0)).ravel(), PANEL)
rows, markers = [], {}
for state in means:
    fold = means[state] - means.drop(columns=state).max(1)  # against the next highest state
    markers[state] = fold[means[state] > 0.1].nlargest(50).index.tolist()
    for profile in ("ig_low", "ig_all"):
        for label, genes in (
            (state, markers[state]),
            (f"{state} (without TIMP1, CHI3L1)", [g for g in markers[state] if g not in NAMED]),
        ):
            if label != state and len(genes) == len(markers[state]):
                continue
            rows.append(dict(state=label, reference=profile, **matched_null(P[profile], genes, mean, det)))
t = pd.DataFrame(rows)
t.to_csv(RES / "fibroblast_states.csv", index=False)
pd.DataFrame(markers).to_csv(RES / "fibroblast_state_markers.csv", index=False)
print(t.round(4).to_string())
for k, v in markers.items():
    print(k, " ".join(v[:15]), "| top-50 attributed:", len(set(v) & set(P.ig_low.nlargest(50).index)))
