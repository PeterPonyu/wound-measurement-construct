"""Attributed and decoder genes in independent bulk arrays of ulcers and intact foot skin (GSE80178)."""

from common import *


def series_matrix():
    with gzip.open(ARRAYS, "rt") as f:
        lines = f.read().splitlines()
    titles = next(x for x in lines if x.startswith("!Sample_title")).split("\t")[1:]
    a, b = lines.index("!series_matrix_table_begin"), lines.index("!series_matrix_table_end")
    frame = pd.read_csv(io.StringIO("\n".join(lines[a + 1 : b])), sep="\t", index_col=0)
    frame.index = frame.index.astype(str)
    return frame, [t.strip('"') for t in titles]


def probe_map():
    """Probe sets of the HuGene 2.0 ST array with one HGNC symbol (Ensembl BioMart)."""
    m = pd.read_csv(DATA / "hugene20_hgnc.tsv.gz", sep="\t", names=["probe", "symbol"], header=0).dropna(
        subset=["probe"]
    )
    m["probe"] = m.probe.map(lambda v: str(int(float(v))))
    m["symbol"] = m.symbol.fillna("").astype(str).str.strip()
    m = m[m.symbol.ne("") & m.symbol.ne("nan")]
    n = m.groupby("probe").symbol.nunique()
    return m[m.probe.isin(n[n == 1].index)].drop_duplicates()


def gene_matrix(expr, mapping):
    """Mean over probe sets per gene, standardized over the 12 arrays."""
    g = expr.join(mapping.set_index("probe"), how="inner").groupby("symbol").mean(numeric_only=True)
    return g.sub(g.mean(axis=1), axis=0).div(g.std(axis=1, ddof=1).replace(0, np.nan), axis=0).dropna()


expr, titles = series_matrix()
MP = probe_map()
z = gene_matrix(expr, MP)
g = np.array(["DFU" if "Ulcer" in t else "NDM" if t.startswith("non-") else "DM" for t in titles])
assert [(g == k).sum() for k in ("DFU", "DM", "NDM")] == [6, 3, 3]
a = pd.read_csv(RES / "attribution_genes.csv", index_col=0)
x = pd.read_csv(RES / "mean_inputs.csv", index_col=0).reindex(a.index)
up = x.mean_input_fibroblast_high > x.baseline_low_fibroblasts
pub = {"MMP1", "MMP3", "MMP11", "HIF1A", "CHI3L1", "TNFAIP6"}
Z = z.to_numpy(float)
ix = {k: i for i, k in enumerate(z.index)}
ov = [k for k in a.index if k in ix]
amean = (
    expr.join(MP.set_index("probe"), how="inner")
    .groupby("symbol")
    .mean(numeric_only=True)
    .mean(1)
    .reindex(z.index)
)
dec = pd.qcut(amean.rank(method="first"), 10, labels=False).to_numpy()
rk = a.loc[ov]
att = list(rk[up[ov]].sort_values("ig_low", ascending=False).index)
de = list(rk.sort_values("decoder_rank").index)
S = {
    "attribution 50": att[:50],
    "decoder 50": de[:50],
    "attribution 10": att[:10],
    "attribution 20": att[:20],
    "attribution 100": att[:100],
    "attribution 50 without published markers": [k for k in att if k not in pub][:50],
    "decoder 10": de[:10],
    "decoder 20": de[:20],
    "decoder 100": de[:100],
    "three naming genes": ["COL3A1", "DCN", "LUM"],
}
rows, vals = [], []
r = np.random.default_rng(20261226)
u, i6, dm = g == "DFU", g != "DFU", g == "DM"
for n, G in S.items():
    G = [k for k in G if k in ix]
    j = np.array([ix[k] for k in G])
    s = Z[j].mean(0)
    vals += [dict(score=n, sample=t, group=k, value=v) for t, k, v in zip(titles, g, s)]
    w = Z[:, u].mean(1) - Z[:, i6].mean(1)
    nul = np.zeros(100000)
    for d_ in range(10):
        m = (dec[j] == d_).sum()
        pool = w[dec == d_]
        nul += pool[r.integers(0, len(pool), (100000, m))].sum(1) if m else 0
    nul /= len(j)
    ob = w[j].mean()
    for c, b in (("6 ulcers v 6 intact", i6), ("6 ulcers v 3 diabetic intact", dm)):
        p, auc = exact_mw(s[u], s[b])
        rows.append(
            dict(
                score=n,
                genes=len(G),
                contrast=c,
                difference=s[u].mean() - s[b].mean(),
                auc=auc,
                p_rank=p,
                p_mean=exact_mean_diff(s[u], s[b]),
                p_matched_sets=float((1 + (nul >= ob - 1e-12).sum()) / 100001) if b is i6 else np.nan,
            )
        )
d = pd.DataFrame(rows)
d.to_csv(RES / "array_contrasts.csv", index=False)
pd.DataFrame(vals).to_csv(RES / "array_scores.csv", index=False)
w = pd.Series(Z[:, u].mean(1) - Z[:, i6].mean(1), index=z.index)
pd.DataFrame(dict(gene=att[:50], ulcer_minus_intact_z=w[att[:50]].to_numpy())).to_csv(
    RES / "array_genes.csv", index=False
)
print(len(ov))
print(d.round(4).to_string())
print("raised among attribution 50:", (w[att[:50]] > 0).sum(), "decoder 50:", (w[de[:50]] > 0).sum())
print(w[att[:20]].round(2).to_dict())
h = pd.DataFrame(
    Z[[ix[k] for k in att[:50]]], index=att[:50], columns=[f"{k}_{i + 1}" for i, k in enumerate(g)]
)
h.to_csv(RES / "array_heatmap.csv")
