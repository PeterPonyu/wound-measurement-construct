"""Topic loading of melanocytes: between groups of people, and beside the loading of fibroblasts."""

from common import *
from scipy.stats import spearmanr

c = foot_cells()
rows, persons = [], []
for lineage in ("fibroblast", "melanocyte"):
    g = c[c.celltype.eq(lineage)].groupby(["patient_id", "group"]).topic_0
    persons.append(g.agg(["mean", "size"]).add_prefix(lineage + "_"))
t = persons[0].join(persons[1], how="outer").reset_index()
t["melanocyte_size"] = t.melanocyte_size.fillna(0)
t.to_csv(RES / "melanocyte_people.csv", index=False)
for least in (10, 20, 50):
    u = t[t.melanocyte_size >= least]
    k = u.group.isin(ULCER)
    v = u.melanocyte_mean
    for name, a, b in (
        ("ulcer_vs_intact", v[k], v[~k]),
        ("ulcer_vs_diabetic_intact", v[k], v[u.group.eq("DM")]),
        ("healed_vs_not", v[u.group.eq("DFU-H")], v[u.group.eq("DFU-NH")]),
    ):
        if min(len(a), len(b)) > 1:
            rows.append(dict(minimum_cells=least, contrast=name, **contrast(a, b, len(u) <= 26)))
    r = spearmanr(u.fibroblast_mean, v)
    rows.append(dict(minimum_cells=least, contrast="rho_with_fibroblasts", n1=len(u), auc=r[0], p_rank=r[1]))
    for lab, s in (("ulcers", u[k]), ("intact", u[~k])):
        r = spearmanr(s.fibroblast_mean, s.melanocyte_mean)
        rows.append(
            dict(
                minimum_cells=least, contrast=f"rho_with_fibroblasts_{lab}", n1=len(s), auc=r[0], p_rank=r[1]
            )
        )
r = pd.DataFrame(rows)
r.to_csv(RES / "melanocyte_contrasts.csv", index=False)
print(t.round(3).to_string())
print(r.round(4).to_string())
