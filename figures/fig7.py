from style import *

F = Fig(7, 6.55)
don = {"PWH26": "#1E4F86", "PWH27": "#4FA69B", "PWH28": "#C2608F"}
C = {"Skin": "#9AA6B4", "Wound1": "#CC4C3B", "Wound7": "#E9A24B", "Wound30": "#4E93BF"}
N = {"Skin": "Intact", "Wound1": "Day 1", "Wound7": "Day 7", "Wound30": "Day 30"}
# A distributions
L = pd.read_parquet(RES / "acute_loadings.parquet")
gr = np.linspace(-2.45, 0, 240)
for j, p in enumerate(don):
    r = F.ax(
        0.5 + 1.12 * j,
        0.3,
        1.02,
        1.85,
        "Acute wound loadings" if j == 0 else None,
        "A" if j == 0 else None,
        lx=0.02,
    )
    for i, k in enumerate(C):
        v = L.topic_0[L.donor.eq(p) & L.condition.eq(k)]
        y = kde(np.log10(v), gr, 0.16)
        y = 1.35 * y / y.max()
        r.fill_between(gr, 3 - i, 3 - i + y, color=C[k], alpha=0.85, lw=0, zorder=i * 2)
        r.plot(gr, 3 - i + y, color="white", lw=0.7, zorder=i * 2 + 1)
        r.text(0, 3 - i + 0.1, f"{len(v):,}", ha="right", fontsize=6.4, zorder=30)
    r.axvline(np.log10(CUT), color="black", lw=0.6, ls=(0, (2, 2)), zorder=20)
    r.set_yticks(np.arange(4) + 0.2, list(N.values())[::-1] if j == 0 else [])
    r.tick_params(axis="y", length=0)
    r.spines["left"].set_visible(False)
    r.set_xlim(-2.45, 0)
    r.set_ylim(-0.05, 4.75)
    r.set_xticks([-2, -1, 0], ["0.01", "0.1", "1"])
    r.text(0.17, 1.0, f"Donor {j + 1}", transform=r.transAxes, va="top")
    r.plot([0.02, 0.14], [0.965] * 2, transform=r.transAxes, color=don[p], lw=1.6)
    if j == 1:
        r.set_xlabel("Topic 0 loading")
F.rec("A", L.groupby(["donor", "condition"]).topic_0.describe().reset_index())
# B change from own intact skin
A = pd.read_csv(RES / "acute_time_course.csv")
H = [
    ("mean loading", "Mean loading"),
    ("frozen cut", "Frozen cut"),
    ("cohort cut", "Cohort cut"),
    ("own intact p95", "Own 95th centile"),
]
for j, (k, l) in enumerate(H):
    h = F.ax(4.38 + 1.27 * (j % 2), 0.3 + 0.99 * (j // 2), 1.12, 0.86, None, "B" if j == 0 else None, lx=3.92)
    q = A[A.readout.eq(k)]
    for r in q.itertuples():
        h.plot(
            range(4),
            [0, r.d1_minus_skin, r.d7_minus_skin, r.d30_minus_skin],
            color=don[r.donor],
            lw=1.2,
            marker="o",
            ms=3.6,
            mec="white",
            mew=0.3,
        )
    h.axhline(0, color="black", lw=0.5, ls=(0, (2, 2)))
    h.set_xticks(range(4), ["Intact", "1", "7", "30"] if j > 1 else [])
    h.set_xlim(-0.2, 3.2)
    h.set_ylim(-0.3, 0.78) if j else h.set_ylim(-0.12, 0.31)
    h.text(1, 0.98, l, transform=h.transAxes, ha="right", va="top", fontsize=6.6)
    if j == 0:
        h.set_title("Change after wounding", loc="left", x=0)
    if j % 2 == 0:
        h.set_ylabel("Change")
    if j > 1:
        h.set_xlabel("Days after wounding")
F.rec("B", A)
# C score and plasma cells over time
P = pd.read_csv(RES / "acute_plasma_cells.csv")
T = list(C)
y0 = 2.72
for j, (col, yl, sc, top) in enumerate(
    (("M", "Fibroblast mean M", 1, 0.36), ("plasma_b", "B/plasma cells (%)", 100, 2.4))
):
    a = F.ax(
        0.5 + 1.3 * j,
        y0,
        0.95,
        1.2,
        "Score and plasma cells" if j == 0 else None,
        "C" if j == 0 else None,
        lx=0.02,
    )
    for p, cc in don.items():
        z = P[P.donor.eq(p)].set_index("condition")[col].reindex(T) * sc
        a.plot(range(4), z, color=cc, lw=1.2, marker="o", ms=3.6, mec="white", mew=0.3)
    a.set_xticks(range(4), ["Intact", "1", "7", "30"])
    a.set_ylim(0, top)
    a.set_ylabel(yl)
    a.set_xlim(-0.2, 3.2)
    a.axvspan(0.55, 1.45, color="#F8E9E6", lw=0, zorder=0) if j == 0 else a.axvspan(
        1.55, 2.45, color="#FBF0DD", lw=0, zorder=0
    )
    if j == 0:
        a.set_xlabel("Days after wounding", x=1.15)
F.rec("C", P)
# D subtypes
c = pd.read_parquet(RES / "acute_cells.parquet")
c = c[c.author_main.eq("Fibroblast")]
s = c.groupby(["author_sub", "condition", "donor"]).topic_0.agg(["mean", "size"]).reset_index()
s = s[s["size"] >= 10]
subs = list(c.author_sub.value_counts().index[:4])
for j, u in enumerate(subs):
    a = F.ax(
        3.46 + 0.84 * j,
        y0,
        0.74,
        1.2,
        "Fibroblast subtypes" if j == 0 else None,
        "D" if j == 0 else None,
        lx=2.96,
    )
    q = s[s.author_sub.eq(u)]
    for d_, cc in don.items():
        z = q[q.donor.eq(d_)].set_index("condition")["mean"].reindex(T)
        a.plot(range(4), z, color=cc, lw=1.2, marker="o", ms=3.4, mec="white", mew=0.3)
    a.set_ylim(0, 0.52)
    a.set_yticks([0, 0.25, 0.5], ["0", "0.25", "0.5"] if j == 0 else [])
    a.set_xticks(range(4), ["0", "1", "7", "30"])
    a.set_xlim(-0.2, 3.2)
    a.text(0.97, 0.99, u, transform=a.transAxes, ha="right", va="top", fontsize=6.6)
    if j == 0:
        a.set_ylabel("Mean loading")
    if j == 1:
        a.set_xlabel("Days after wounding (0, intact)", x=1.05)
F.rec("D", s)
# E overlap with single intact donors as reference
R = pd.read_csv(RES / "shared_genes.csv")
I = pd.read_csv(RES / "shared_genes_intact_donors.csv")
y1 = 4.5
e = F.ax(0.5, y1, 1.3, 1.4, "Shared top genes", "E", lx=0.02)
D1 = R[R.contrast.str.contains("day1_minus")]
D7 = R[R.contrast.str.contains("day7_minus")]
for i, q in enumerate((D1, D7)):
    for r in q.itertuples():
        e.scatter(
            i + {"PWH26": -0.16, "PWH27": 0, "PWH28": 0.16}[r.contrast[:5]],
            r.shared,
            s=24,
            color=don[r.contrast[:5]],
            lw=0,
            zorder=3,
        )
lo = I[I.score < 0.05]
e.scatter(2 + swarm(lo.overlap_with_ulcer, 0.3, 0.07), lo.overlap_with_ulcer, s=14, color="#9AA6B4", lw=0)
hi = I[I.score >= 0.05]
e.scatter(2 + np.array([-0.1, 0.1]), hi.overlap_with_ulcer, s=14, fc="white", ec="black", lw=0.8)
e.set_xticks(range(3), ["Day 1", "Day 7", "Intact\\ndonor".replace("\\n", "\n")])
e.set_xlim(-0.5, 2.5)
e.set_ylim(-1, 42)
e.set_ylabel("Shared with ulcers, of 50")
F.rec("E", pd.concat([R, I]))
# F genes
d = pd.read_csv(RES / "acute_attribution_differences.csv", index_col=0)
col = ["ulcer_minus_intact"] + [f"{p}_day{k}_minus_intact" for k in (1, 7) for p in don]
f = 100 * d[col] / d[col].abs().sum()
sh = R[R.contrast.eq("all three donors at day 1")].genes.iloc[0].split(", ")
uo = R[R.contrast.str.startswith("ulcer top 20")].genes.iloc[0].split(", ")
ao = R[R.contrast.str.endswith("not in ulcer top 50")].genes.iloc[0].split(", ")
G = sh + uo + ao
V = f.loc[G]
h = F.ax(2.86, y1, 3.62, 1.4, "Response genes", "F", lx=2.02)
im = h.imshow(
    V.T.clip(-6, 6),
    aspect="auto",
    cmap=mpl.colors.LinearSegmentedColormap.from_list(
        "d", ["#2E6FA8", "#A9CBE6", "white", "#F0A98F", "#B23A2E"]
    ),
    vmin=-6,
    vmax=6,
)
h.set_xticks(range(len(G)), G, rotation=90, fontsize=6)
h.set_yticks(
    range(7),
    ["Ulcers", "Day 1, donor 1", "donor 2", "donor 3", "Day 7, donor 1", "donor 2", "donor 3"],
    fontsize=6.4,
)
h.tick_params(length=0, pad=1.5)
[h.spines[k].set_visible(False) for k in h.spines]
for x in (len(sh) - 0.5, len(sh) + len(uo) - 0.5):
    h.axvline(x, color="black", lw=0.8)
for yv in (0.5, 3.5):
    h.axhline(yv, color="black", lw=0.8)
for x, l in (
    (len(sh) / 2 - 0.5, "Ulcers and all donors"),
    (len(sh) + len(uo) / 2 - 0.5, "Ulcers"),
    (len(sh) + len(uo) + len(ao) / 2 - 0.5, "Acute only"),
):
    h.text(x, -0.72, l, ha="center", va="bottom", fontsize=6.4)
h.set_title("Response genes", loc="left", x=-0.175)
cb = F.ax(6.56, y1 + 0.1, 0.06, 1.1)
F.f.colorbar(im, cax=cb, ticks=[-6, 0, 6])
cb.tick_params(length=1.5)
cb.set_title("%", fontsize=6.6, pad=3)
F.rec("F", V.reset_index(names="gene"))
F.save()
