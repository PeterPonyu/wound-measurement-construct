"""Composition readout, specimens, repeated biopsies and lineage means."""

from common import *

c = foot_cells()
f = c[c.celltype.eq("fibroblast")]
o = {}
t = c.assign(F=c.celltype.eq("fibroblast")).groupby(["patient_id", "group"]).F.mean().reset_index()
g = group_contrasts(t, ("F",), True)
print(g.round(4).to_string())
g.to_csv(RES / "composition_contrasts.csv", index=False)
s = (
    f.assign(h=f.topic_0 > CUT)
    .groupby("sample_title")
    .agg(
        p=("patient_id", "first"),
        g=("group", "first"),
        n=("h", "size"),
        M=("topic_0", "mean"),
        W=("h", "mean"),
        umi=("library_size", "median"),
    )
)
mix = pd.crosstab(c.sample_title, c.celltype, normalize="index")
s = s.join(mix)
s.to_csv(RES / "specimens.csv")
print(
    s.loc[
        ["G4", "G23", "G33", "G34", "G7", "G8", "G16"],
        ["p", "g", "n", "M", "W", "umi", "keratinocyte", "sweat_gland", "t_cell", "b_plasma"],
    ]
    .round(4)
    .to_string()
)
oth = s[s.g.isin(["H", "DM"]) & ~s.index.isin(["G16", "G1A", "G3A"])]
print(
    "other intact medians",
    oth[["keratinocyte", "sweat_gland", "t_cell", "b_plasma"]].median().round(4).to_dict(),
)
print(s.loc[["G1A", "G3A"], ["p", "W", "keratinocyte"]].round(4).to_string())
d = c[c.role.eq("discovery_foot")]
print(d.groupby("celltype").topic_0.agg(["mean", "size", lambda x: (x > CUT).mean()]).round(4).to_string())
fd = d[d.celltype.eq("fibroblast")]
print(
    "mass share",
    round(fd.topic_0.sum() / d.topic_0.sum(), 4),
    "of above-cut",
    round((fd.topic_0 > CUT).sum() / (d.topic_0 > CUT).sum(), 4),
    "fib discovery",
    len(fd),
    "all foot fib",
    len(f),
)
u = f[f.group.isin(ULCER)]
pu = people(u)
b = f.assign(h=f.topic_0 > CUT).groupby(["patient_id", "group"]).h.mean()
print(
    "people with W>0.02:",
    (b[b.index.get_level_values(1).isin(ULCER)] > 0.02).sum(),
    (b[~b.index.get_level_values(1).isin(ULCER)] > 0.02).sum(),
)
# biopsies as units, M: healed 9, not healed 5
q = s[s.g.isin(ULCER)]
print("biopsy level", contrast(q.M[q.g.eq("DFU-H")], q.M[q.g.eq("DFU-NH")], True))
