"""How often some topic of 15 separates 7 from 4 patients perfectly when labels are exchanged."""

from common import *
from scipy.stats import rankdata

c = foot_cells()
T = [f"topic_{k}" for k in range(15)]
out = []
for nm, q in (("fibroblasts", c[c.celltype.eq("fibroblast")]), ("all cells", c)):
    t = q[q.group.isin(ULCER)].groupby(["patient_id", "group"])[T].mean().reset_index()
    y = t.group.eq("DFU-H").to_numpy()
    R = np.apply_along_axis(rankdata, 0, t[T].to_numpy())
    H = np.array([np.isin(np.arange(11), z) for z in itertools.combinations(range(11), 7)])
    a = np.abs((H @ R - 28) / 28 - 0.5).max(1)
    ob = np.abs((y @ R - 28) / 28 - 0.5).max()
    out.append(
        dict(
            cells=nm,
            relabellings=len(a),
            perfect=int((a >= 0.5 - 1e-9).sum()),
            share=float((a >= 0.5 - 1e-9).mean()),
            observed_max_distance=ob,
            p_over_topics=float((a >= ob - 1e-9).mean()),
        )
    )
d = pd.DataFrame(out)
d.to_csv(RES / "perfect_separation.csv", index=False)
print(d)
