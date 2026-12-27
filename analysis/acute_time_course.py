"""Acute wounds: change from each donor's own intact skin for the mean loading and three cuts."""

from common import *
from sklearn.mixture import GaussianMixture

a = pd.read_parquet(RES / "acute_cells.parquet")
a = a[a.author_main.eq("Fibroblast")]
T = ["Skin", "Wound1", "Wound7", "Wound30"]
g = GaussianMixture(2, n_init=10, random_state=0).fit(a.topic_0.to_numpy()[:, None])
own = float(g.means_.mean())
q95 = a[a.condition.eq("Skin")].groupby("donor").topic_0.quantile(0.95)
R = {
    "mean loading": a.topic_0,
    "frozen cut": (a.topic_0 > CUT).astype(float),
    "cohort cut": (a.topic_0 > own).astype(float),
    "own intact p95": (a.topic_0 > a.donor.map(q95)).astype(float),
}
rows = []
for k, v in R.items():
    t = a.assign(v=v).groupby(["donor", "condition"]).v.mean().unstack()[T]
    for p, r in t.iterrows():
        rows.append(
            dict(
                readout=k,
                donor=p,
                **r.to_dict(),
                d1_minus_skin=r.Wound1 - r.Skin,
                d7_minus_skin=r.Wound7 - r.Skin,
                d30_minus_skin=r.Wound30 - r.Skin,
                d30_minus_d7=r.Wound30 - r.Wound7,
                d30_minus_d1=r.Wound30 - r.Wound1,
            )
        )
d = pd.DataFrame(rows)
d.to_csv(RES / "acute_time_course.csv", index=False)
print(f"cohort cut {own:.4f}")
print(d.round(3).to_string())
q = a.groupby(["donor", "condition"]).topic_0.describe(percentiles=[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
q.to_csv(RES / "acute_distributions.csv")
a[["donor", "condition", "topic_0"]].to_parquet(RES / "acute_loadings.parquet")
s = {
    k: dict(
        day1_rise_all=bool((b.d1_minus_skin > 0).all()),
        day30_below_day1_all=bool((b.d30_minus_d1 < 0).all()),
        day30_below_day7_all=bool((b.d30_minus_d7 < 0).all()),
    )
    for k, b in d.groupby("readout")
}
save(dict(cohort_cut=own, own_intact_p95=q95.to_dict(), checks=s), "acute_cuts.json")
print(json.dumps(s, indent=1))
