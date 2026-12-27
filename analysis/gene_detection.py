"""Detection of CXCL13, CHI3L1 and other genes in fibroblasts, by loading, person and plasma-cell content."""

from common import *
from scipy.stats import spearmanr

c = foot_cells()
c = c[c.celltype.eq("fibroblast")]
X, k = panel_counts(c)
G = ["CXCL13", "CHI3L1", "CHI3L2", "TIMP1", "MMP1", "IER3"]
D = pd.DataFrame({g: (np.asarray(X[:, int(np.flatnonzero(PANEL == g)[0])].todense()).ravel() > 0) for g in G})
D["hi"] = (k.topic_0 > CUT).to_numpy()
D["p"] = k.patient_id.to_numpy()
D["g"] = k.group.to_numpy()
u = D.g.isin(ULCER)
print((100 * D.groupby([u.rename("ulcer"), "hi"])[G].mean()).round(2))
P = pd.read_csv(RES / "composition_people.csv").set_index("patient_id")
d = (100 * D.groupby("p")[G].mean()).join(P[["group", "M", "B_plasma", "fibro_UMI"]])
U = d.group.isin(ULCER)
r = [
    dict(
        gene=g,
        rho_plasma_26=spearmanr(d[g], d.B_plasma)[0],
        p_26=spearmanr(d[g], d.B_plasma)[1],
        rho_plasma_ulcer=spearmanr(d[g][U], d.B_plasma[U])[0],
        p_ulcer=spearmanr(d[g][U], d.B_plasma[U])[1],
        people_with_1pct_ulcer=int((d[g][U] > 1).sum()),
        people_with_1pct_intact=int((d[g][~U] > 1).sum()),
        p_ulcer_v_intact=exact_mw(d[g][U], d[g][~U])[0],
        auc_ulcer_v_intact=exact_mw(d[g][U], d[g][~U])[1],
    )
    for g in G
]
r = pd.DataFrame(r)
print(r.round(4).to_string())
r.to_csv(RES / "gene_detection.csv", index=False)
d.to_csv(RES / "gene_detection_people.csv")
(100 * D.groupby([u.rename("ulcer"), "hi"])[G].mean()).reset_index().to_csv(
    RES / "gene_detection_cells.csv", index=False
)
