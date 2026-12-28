"""Figure 2: the workflow on lupus blood, where the answer is known."""

from style import *
from scipy.stats import mannwhitneyu

F = Fig(2, 4.12)
L = pd.read_csv(RES / "lupus_people.csv")
Q = pd.read_parquet(RES / "lupus_ratios.parquet")
A = pd.read_csv(RES / "lupus_attribution.csv")
# A the topic search
for j, (sc, x, ti) in enumerate((("whole blood", 0.5, "Whole blood"), ("monocytes", 1.98, "Monocytes"))):
    h = F.ax(x, 0.3, 1.36, 1.36, ti, "A" if j == 0 else None, lx=0.02)
    q = Q[Q.scope.eq(sc)]
    for s in range(3):
        v = q.ratio[q.seed.eq(s) & q.kind.eq("relabelled")]
        cnt, bb = np.histogram(v, np.arange(1, 2.4, 0.02))
        h.stairs(100 * cnt / len(v), bb, fill=True, color=["#C9CED6", "#A9B1BD", "#8A95A5"][s], alpha=0.55)
        ob = q.ratio[q.seed.eq(s) & q.kind.eq("observed")].to_numpy()
        h.scatter(ob, np.full(15, -2.6 - 2.3 * s), s=7, color="#9CB9D3", lw=0)
        h.scatter(ob.max(), -2.6 - 2.3 * s, s=20, color=LUP, lw=0, zorder=4)
    h.axhline(0, color="black", lw=0.6)
    h.set_xlim(0.58, 2.32)
    h.set_ylim(-8.9, 20)
    h.set_yticks([0, 10, 20], ["0", "10", "20"] if j == 0 else [])
    h.set_xlabel("Lupus / control ratio")
    if j == 0:
        h.set_ylabel("Relabellings (%)")
    h.annotate(
        "Selected topic",
        (q.ratio[q.kind.eq("observed")].max(), -1.2),
        xytext=(1.72, 7),
        ha="center",
        arrowprops=dict(arrowstyle="-", lw=0.5),
    )
F.rec("A", Q.groupby(["scope", "seed", "kind"]).ratio.describe(percentiles=[0.5, 0.95]).reset_index())


# B people
def groups(ax, frame, col, yl):
    for i, (gname, cc) in enumerate(((False, CTL), (True, LUP))):
        v = frame[col][frame.lupus.eq(gname)].to_numpy()
        ax.scatter(i + swarm(v, 0.36, 0.02), v, s=6, color=cc, lw=0, alpha=0.9)
        ax.plot([i - 0.34, i + 0.34], [np.mean(v)] * 2, color="black", lw=1.3)
    ax.set_xticks([0, 1], ["Control", "Lupus"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel(yl)
    x, y = (frame[col][frame.lupus.eq(k_)] for k_ in (True, False))
    u = mannwhitneyu(x, y).statistic / len(x) / len(y)
    ax.text(0.5, 1.0, f"AUC {u:.2f}", transform=ax.transAxes, ha="center", va="top")
    return u


one = L[L.scope.eq("whole blood") & L.seed.eq(0)]
mo = L[L.scope.eq("monocytes")]
h = F.ax(3.86, 0.3, 0.74, 1.36, "Monocyte share", "B", lx=3.42)
groups(h, one, "monocyte_fraction", "Share of blood cells")
h.set_ylim(0, 0.7)
h.set_yticks([0, 0.2, 0.4, 0.6])
i_ = F.ax(5.0, 0.3, 0.74, 1.36, "Blood topic")
groups(i_, one, "M", "Mean loading in monocytes")
i_.set_ylim(0.45, 0.86)
i_.set_yticks([0.5, 0.6, 0.7, 0.8])
k_ = F.ax(6.08, 0.3, 0.74, 1.36, "Monocyte topic")
groups(k_, mo[mo.seed.eq(0)], "M", "")
k_.set_ylim(0, 0.325)
k_.set_yticks([0, 0.1, 0.2, 0.3])
F.rec("B", pd.concat([one, mo]))
# C genes of the monocyte topic
y0 = 2.32
at = A[A.scope.eq("monocytes")]
mm = (
    at.groupby("gene")
    .agg(v=("attribution", "mean"), s=("seed", "size"), ifn=("interferon_alpha", "first"))
    .query("s==3")
    .sort_values("v", ascending=False)
    .head(12)
)
p = F.ax(0.72, y0, 1.18, 1.36, "Leading genes", "C", lx=0.02)
yy = np.arange(len(mm))
p.barh(yy, mm.v, 0.74, color=[LUP if q else "#AEB7C2" for q in mm.ifn], lw=0)
for s, q in at[at.gene.isin(mm.index)].groupby("seed"):
    p.scatter(q.attribution, [list(mm.index).index(z) for z in q.gene], s=4, color="black", lw=0, zorder=3)
p.set_yticks(yy, mm.index, fontsize=6.4)
p.set_ylim(len(mm) - 0.4, -0.6)
p.set_xlabel("Attribution")
p.set_xticks([0, 0.01, 0.02], ["0", "0.01", "0.02"])
p.tick_params(axis="y", length=0)
p.legend(
    handles=[
        Rectangle((0, 0), 1, 1, fc=LUP, label="IFN-α set"),
        Rectangle((0, 0), 1, 1, fc="#AEB7C2", label="Other"),
    ],
    loc="lower right",
    handlelength=0.8,
    handleheight=0.8,
)
F.rec("C", at)
# D published gene sets as scores
U = pd.read_csv(RES / "published_scores_auc.csv", index_col=0)
PW = pd.read_csv(RES / "published_scores_within_types.csv")
B1, B2 = U["whole blood"], U["classical monocytes"]
a = F.ax(2.56, y0, 1.42, 1.36, "Hallmark scores", "D", lx=2.14)
hi = ["INTERFERON_ALPHA_RESPONSE", "INTERFERON_GAMMA_RESPONSE"]
o_ = ~B1.index.isin(hi)
a.scatter(B1[o_], B2[o_], s=10, color="#A9B4C2", lw=0)
a.scatter(B1[hi], B2[hi], s=22, color=LUP, lw=0, zorder=3)
a.axhline(0.5, color="black", lw=0.5, ls=(0, (2, 2)))
a.axvline(0.5, color="black", lw=0.5, ls=(0, (2, 2)))
a.annotate("IFN-α", (B1[hi[0]], B2[hi[0]]), xytext=(-4, 3), textcoords="offset points", ha="right")
a.annotate("IFN-γ", (B1[hi[1]], B2[hi[1]]), xytext=(-5, -7), textcoords="offset points", ha="right")
a.set_xlim(0.3, 0.86)
a.set_ylim(0.3, 0.86)
a.set_xticks([0.4, 0.6, 0.8])
a.set_yticks([0.4, 0.6, 0.8])
a.set_xlabel("AUC, all blood cells")
a.set_ylabel("AUC, classical monocytes")
F.rec("D", U.reset_index())
assert B1.min() > 0.3 and B2.min() > 0.3, (B1.min(), B2.min())
# E people needed
N = pd.read_csv(RES / "people_needed.csv", keep_default_na=False)
s = F.ax(4.72, y0, 2.1, 1.36, "People needed", "E", lx=4.28)
q = N[N.kind.eq("lupus") & N.n1.eq(N.n0)]
for sd, z in q.groupby("seed"):
    s.plot(z.n1, 100 * z.detected, color=LUP, lw=1, alpha=0.8, marker="o", ms=3, mew=0)
z = N[N.kind.eq("null")]
assert len(z) == 15
s.scatter(z.n1, 100 * z.detected, s=9, color="#8A95A5", lw=0, zorder=3)
z = N[N.n0.eq(4) & N.n1.eq(7)]
s.scatter([5.5] * 3, 100 * z.detected, marker="D", s=15, color="black", lw=0, zorder=4)
s.axhline(80, color="black", lw=0.6, ls=(0, (2, 2)))
s.axhline(5, color="black", lw=0.6, ls=(0, (2, 2)))
s.set_xlim(2, 41.5)
s.set_ylim(0, 103)
s.set_xticks([4, 10, 20, 30, 40])
s.set_yticks([0, 20, 40, 60, 80, 100])
s.set_xlabel("People per group")
s.set_ylabel("Detected (%)", labelpad=1)
s.text(6.8, 33, "7 patients, 4 controls", va="center")
s.text(41, 9, "Controls against controls", ha="right")
F.rec("E", N)
F.save()
