"""Replay the trained model, then the primary contrasts and the variance share by cut."""

from common import *

c = foot_cells()
f = c[c.celltype.eq("fibroblast")]
C, m = panel_counts(f)
X = to_gpu(library_normalize(C))
t = theta(frozen_model(), X)[:, 0]
d = float(np.abs(t - m.topic_0).max())
print("max projection difference", d)
assert d < 1e-4
pt = people(f)
g = group_contrasts(pt, mean_p=True)
g.to_csv(RES / "primary_contrasts.csv", index=False)
print(g[["readout", "contrast", "diff", "diff_ci", "auc", "auc_ci", "p_rank", "p_mean"]].round(4).to_string())
z = g.set_index(["readout", "contrast"])
# variance share over cuts, discovery fibroblasts
D = f[f.role.eq("discovery_foot")]
assert len(D) == 19410
rows = []
for cut in sorted(list(np.arange(0.08, 0.41, 0.02)) + [CUT, 0.05, 0.5, 0.6]):
    y = D.topic_0.to_numpy(float)
    hi = y > cut
    mL, mH = y[~hi].mean(), y[hi].mean()
    for unit, k in (("specimens", "gsm"), ("people", "patient_id")):
        q = D.assign(y=y, hi=hi).groupby(k).agg(M=("y", "mean"), W=("hi", "mean"))
        A = (1 - q.W) * mL + q.W * mH
        R_ = q.M - A
        rows.append(
            dict(
                cut=cut,
                unit=unit,
                prevalence=A.var(ddof=0) / q.M.var(ddof=0),
                within=R_.var(ddof=0) / q.M.var(ddof=0),
                in_range=bool(0.08 - 1e-9 <= cut <= 0.40 + 1e-9),
            )
        )
v = pd.DataFrame(rows)
v.to_csv(RES / "variance_share_by_cut.csv", index=False)
print(v.pivot(index="cut", columns="unit", values="prevalence").round(3).T.to_string())
fz = v[np.isclose(v.cut, CUT)].set_index("unit").prevalence
assert round(100 * fz["specimens"], 1) == 88.4 and round(100 * fz["people"], 1) == 89.1
print("range over 18 cuts", v[v.in_range].groupby("unit").prevalence.agg(["min", "max"]).round(3).to_dict())
