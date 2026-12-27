"""Shared functions: counts, lineage gate, topic model, exact tests, integrated gradients, gene-set comparison.

Folders: model/ (trained model), data/ (derived inputs), raw/ (files downloaded from public archives, or RAW_DATA),
work/ (large intermediate files, or WORK), results/ (tables written by the analyses).
"""

import csv
import gzip
import hashlib
import io
import itertools
import json
import os
import re
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
MODEL, DATA, RES = ROOT / "model", ROOT / "data", ROOT / "results"
RAW = Path(os.environ.get("RAW_DATA", ROOT / "raw"))
WORK = Path(os.environ.get("WORK", ROOT / "work"))
RES.mkdir(exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
FOOT_TAR = RAW / "GSE165816_RAW.tar"
ACUTE = RAW / "GSE241132"
ARRAYS = RAW / "GSE80178_series_matrix.txt.gz"
LUPUS = RAW / "lupus_blood.h5ad"
HALLMARK = RAW / "h.all.v2024.1.Hs.symbols.gmt"
CUT = 0.18429584801197052
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ULCER = ["DFU-H", "DFU-NH"]
TOPICS = [f"topic_{k}" for k in range(15)]
ANCHORS = (
    "CDKN1A FOS JUNB IL1B TLR4 NLRP3 TNF IFNG MMP1 MMP3 MMP13 CHI3L1 TIMP1 COL7A1 NRG1 ASPN "
    "KRT14 KRT5 CD68 CD163 PRG4 THY1 VEGFA"
).split()


# ---------------------------------------------------------------- topic model
class Encoder(nn.Module):
    def __init__(self, genes, hidden, topics, dropout=0.1):
        super().__init__()
        half = hidden // 2
        self.net = nn.Sequential(
            nn.Linear(genes, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, half), nn.BatchNorm1d(half), nn.ReLU(), nn.Dropout(dropout),
        )  # fmt: skip
        self.fc_mu = nn.Linear(half, topics)
        self.fc_logvar = nn.Linear(half, topics)

    def forward(self, x):
        h = self.net(x)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, topics, genes):
        super().__init__()
        self.beta_raw = nn.Parameter(torch.randn(topics, genes) * 0.02)

    @property
    def beta(self):
        return torch.softmax(self.beta_raw, dim=-1)

    def forward(self, theta):
        return theta @ self.beta


class TopicModel(nn.Module):
    """Logistic-normal topic model on gene proportions: cross-entropy plus a weighted Gaussian KL term."""

    def __init__(self, genes, num_topics=15, hidden_dim=256, kl_weight=0.01):
        super().__init__()
        self.num_topics, self.kl_weight = num_topics, kl_weight
        self.encoder = Encoder(genes, hidden_dim, num_topics)
        self.decoder = Decoder(num_topics, genes)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar) if self.training else mu
        theta = torch.softmax(z, dim=-1)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean()
        ce = -torch.sum(x * torch.log(self.decoder(theta) + 1e-10), dim=-1).mean()
        return {"loss": ce + self.kl_weight * kl, "theta": theta}


PANEL = np.load(MODEL / "panel.npy").astype(str)
STATE = torch.load(MODEL / "topic_model.pt", map_location="cpu", weights_only=True)
BETA = torch.softmax(STATE["decoder.beta_raw"], -1).numpy().astype(np.float64)


def frozen_model(device=DEV):
    m = TopicModel(len(PANEL), 15, int(STATE["encoder.net.0.weight"].shape[0]))
    m.load_state_dict(STATE)
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def derive_seed(*parts):
    """A seed named by its purpose, so that random streams do not depend on one another."""
    text = json.dumps(list(parts), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little") % (2**31 - 1) + 1


def to_gpu(P):
    return torch.from_numpy(np.asarray(P.todense() if sp.issparse(P) else P, dtype=np.float32)).to(DEV)


def fit(X, K=15, seed=0, steps=40000, batch=512, lr=1e-3, kl=0.01, loss="proportion", lib=None, hidden=256):
    """Train a topic model. loss='multinomial' uses -sum(count * log p) + KL per cell over the mean library size."""
    torch.manual_seed(derive_seed("topic-init", seed, K))
    g = torch.Generator().manual_seed(derive_seed("topic-batches", seed, K))
    m = TopicModel(X.shape[1], K, hidden, kl).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    m.train()
    trace = []
    if loss == "multinomial":
        w = torch.as_tensor(np.asarray(lib, np.float32), device=DEV)
        w0 = w.mean()
    for s in range(steps):
        r = torch.randint(X.shape[0], (batch,), generator=g).to(DEV)
        xb = X[r]
        if loss == "proportion":
            value = m(xb)["loss"]
        else:
            mu, lv = m.encoder(xb)
            q = m.decoder(torch.softmax(m.reparameterize(mu, lv), -1))
            ce = -(xb * torch.log(q + 1e-10)).sum(-1)
            k = -0.5 * (1 + lv - mu**2 - lv.exp()).sum(-1)
            value = ((w[r] * ce + k) / w0).mean()
        opt.zero_grad(set_to_none=True)
        value.backward()
        opt.step()
        if s % 1000 == 0 or s == steps - 1:
            trace.append(float(value.detach()))
            assert np.isfinite(trace[-1]), f"non-finite loss at step {s}"
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, trace


def theta(m, X, bs=8192):
    """Topic weights, softmax of the encoder mean."""
    with torch.inference_mode():
        return np.vstack(
            [torch.softmax(m.encoder(X[s : s + bs])[0], -1).cpu().numpy() for s in range(0, X.shape[0], bs)]
        )


def beta(m):
    return m.decoder.beta.detach().cpu().numpy().astype(np.float64)


def match_topics(reference, new):
    """One-to-one matching of topics by the correlation of square-root gene weights."""
    from scipy.optimize import linear_sum_assignment

    a, b = (np.sqrt(np.asarray(x, np.float64)) for x in (reference, new))
    a, b = ((x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True) for x in (a, b))
    r = np.clip(a @ b.T / a.shape[1], -1, 1)
    return r, dict(zip(*(map(int, i) for i in linear_sum_assignment(-r))))


def match0(b, panel=PANEL):
    """Counterpart of topic 0 in a new model: (matched topic, correlation, best topic, its correlation)."""
    panel, ref = np.asarray(panel).astype(str), BETA
    if len(panel) != len(PANEL) or (panel != PANEL).any():
        shared = sorted(set(PANEL) & set(panel))
        ref, b = BETA[:, pd.Index(PANEL).get_indexer(shared)], b[:, pd.Index(panel).get_indexer(shared)]
    r, pair = match_topics(ref, b)
    return pair.get(0), float(r[0, pair[0]]) if 0 in pair else None, int(r[0].argmax()), float(r[0].max())


def gmm_midpoint(values):
    """Midpoint between the means of a two-component Gaussian mixture."""
    from sklearn.mixture import GaussianMixture

    values = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    return float(np.mean(GaussianMixture(n_components=2, random_state=0).fit(values).means_))


def ig(m, x, base, k=0, steps=128, bs=512):
    """Integrated gradients of the weight of topic k, trapezoid rule."""
    a = torch.linspace(0, 1, steps + 1, device=DEV)
    w = torch.ones(steps + 1, device=DEV)
    w[0] = w[-1] = 0.5
    w /= steps
    out = []
    for s in range(0, x.shape[0], bs):
        xb = x[s : s + bs]
        G = torch.zeros_like(xb)
        for ai, wi in zip(a, w):
            z = (base + ai * (xb - base)).requires_grad_(True)
            G += wi * torch.autograd.grad(torch.softmax(m.encoder(z)[0], -1)[:, k].sum(), z)[0]
        out.append(((xb - base) * G).detach().cpu().numpy())
    return np.vstack(out)


# ---------------------------------------------------------------- counts, quality control, lineage gate
TECHNICAL = re.compile(
    r"^MT-|^mt-|^RP[LS]\d|^Rp[ls]\d|^MALAT1$|^Malat1$|^MT[12][A-Z]$|^HSP(A1|90A)|^Hsp(a1|90a)"
)


def technical_gene_mask(genes):
    """Mitochondrial, ribosomal, metallothionein and heat-shock genes and MALAT1."""
    return np.array([bool(TECHNICAL.match(str(g))) for g in genes], dtype=bool)


def read_count_member(payload, compressed=True, chunk_rows=256, max_cells=None):
    """Dense genes-by-cells table to a sparse cells-by-genes matrix; returns counts, genes, barcodes, columns."""

    def source():
        buf = io.BytesIO(payload)
        return gzip.GzipFile(fileobj=buf, mode="rb") if compressed else buf

    with io.TextIOWrapper(source(), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header, first = next(reader), next(reader)
    # The index column may or may not have a heading.
    barcodes = np.asarray(header if len(first) == len(header) + 1 else header[1:], dtype=str)
    assert len(barcodes) and len(set(barcodes)) == len(barcodes), "missing or duplicated barcodes"
    n, names = len(barcodes), ["__gene__", *barcodes]
    barcodes = barcodes[:max_cells] if max_cells else barcodes
    blocks, genes = [], []
    with source() as stream:
        for frame in pd.read_csv(
            stream, header=0, names=names, index_col=0, usecols=range(len(barcodes) + 1), chunksize=chunk_rows
        ):
            values = frame.to_numpy()
            assert (values >= 0).all() and (values == np.floor(values)).all(), "counts must be whole numbers"
            genes.extend(frame.index.astype(str))
            blocks.append(sp.csr_matrix(values.T.astype(np.int32)))
    assert blocks and len(set(genes)) == len(genes), "missing or duplicated gene symbols"
    X = sp.hstack(blocks, format="csr", dtype=np.int32)
    X.sum_duplicates()
    X.sort_indices()
    X.eliminate_zeros()
    return X, np.asarray(genes, dtype=str), barcodes, n


def library_normalize(X):
    """Counts to proportions per cell."""
    X = X.astype(np.float32).tocsr()
    totals = np.asarray(X.sum(axis=1)).ravel()
    totals[totals == 0] = 1.0
    return sp.csr_matrix(sp.diags((1.0 / totals).astype(np.float32)) @ X)


def align_panel(counts, genes, panel):
    """Columns in panel order; genes that the matrix does not list are set to zero."""
    pos = pd.Index(genes).get_indexer(panel)
    present = np.flatnonzero(pos >= 0)
    sub = counts[:, pos[present]].tocoo()
    return sp.csr_matrix(
        (sub.data, (sub.row, present[sub.col])), shape=(counts.shape[0], len(panel)), dtype=np.int32
    ), len(present)


def thin_counts(counts, rate, seed, gsm):
    """Binomial thinning with one random stream per specimen."""
    out = counts.copy()
    out.sum_duplicates()
    out.sort_indices()
    if rate < 1:
        s = [int(seed), int(round(rate * 1000000)), int(re.fullmatch(r"GSM(\d+)", gsm).group(1))]
        rng = np.random.default_rng(np.random.SeedSequence(s))
        out.data = rng.binomial(out.data, rate).astype(counts.dtype)
        out.eliminate_zeros()
    return out


def qc_metrics(counts, genes, minimum_genes=200, maximum_mito=0.2):
    """Cells kept: at least 200 genes and at most 20% mitochondrial counts."""
    detected = np.asarray((counts > 0).sum(axis=1)).ravel()
    library = np.asarray(counts.sum(axis=1)).ravel().astype(np.int64)
    mt = np.flatnonzero([bool(re.match(r"^(MT-|mt-)", str(g))) for g in genes])
    total = library.astype(np.float64)
    total[total == 0] = 1.0
    mito = np.asarray(counts[:, mt].sum(axis=1)).ravel() / total if mt.size else np.zeros(counts.shape[0])
    return (detected >= minimum_genes) & (mito <= maximum_mito), detected, library, mito


def load_marker_reference(path=MODEL / "marker_reference.csv"):
    t = pd.read_csv(path)
    ref = {"lineages": list(t.lineage.unique()), "marker_genes": list(dict.fromkeys(t.gene))}
    ref["markers_by_lineage"] = {k: b.gene.tolist() for k, b in t.groupby("lineage", sort=False)}
    ref["means"] = {k: b.mean_log1p_cp10k.to_numpy(np.float32) for k, b in t.groupby("lineage", sort=False)}
    ref["sds"] = {k: b.sd_log1p_cp10k.to_numpy(np.float32) for k, b in t.groupby("lineage", sort=False)}
    return ref


def frozen_gate(counts, genes, reference):
    """Lineage with the highest mean standardized marker expression; returns labels, margin, detected markers."""
    values = align_panel(counts, genes, reference["marker_genes"])[0].toarray().astype(np.float32)
    detected = (values > 0).sum(axis=1)
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
    totals[totals == 0] = 1
    values *= (1e4 / totals)[:, None]
    np.log1p(values, out=values)
    where = {g: i for i, g in enumerate(reference["marker_genes"])}
    scores = np.zeros((len(values), len(reference["lineages"])), dtype=np.float32)
    for j, k in enumerate(reference["lineages"]):
        sd = np.where(reference["sds"][k] == 0, 1.0, reference["sds"][k])
        cols = [where[g] for g in reference["markers_by_lineage"][k]]
        scores[:, j] = ((values[:, cols] - reference["means"][k]) / sd).mean(axis=1)
    labels = np.asarray([reference["lineages"][i] for i in np.argsort(-scores, axis=1)[:, 0]])
    ordered = np.sort(scores, axis=1)
    return labels.astype(str), ordered[:, -1] - ordered[:, -2], detected


def project_panel(counts, model, device="cpu", batch_size=512):
    """Topic weights of cells with at least one panel count."""
    X, ok = library_normalize(counts), np.asarray(counts.sum(axis=1)).ravel() > 0
    out = np.full((counts.shape[0], model.num_topics), np.nan, dtype=np.float32)
    model.eval()
    rows = np.flatnonzero(ok)
    with torch.inference_mode():
        for s in range(0, len(rows), batch_size):
            r = rows[s : s + batch_size]
            mu, _ = model.encoder(torch.from_numpy(X[r].toarray()).to(device))
            out[r] = torch.softmax(mu, dim=-1).cpu().numpy()
    return out, ok


def select_genes(counts, genes, train, n_top=7000, pinned=ANCHORS):
    """Most dispersed genes among training cells, without technical genes, plus the anchor genes."""
    X = counts[train]
    ok = np.flatnonzero(np.asarray((X > 0).sum(0)).ravel() >= 10)
    X, g = X[:, ok].astype(np.float32).tocsr(), np.asarray(genes)[ok]
    totals = np.asarray(X.sum(axis=1)).ravel()
    totals[totals == 0] = 1.0
    X = sp.csr_matrix(sp.diags((1e4 / totals).astype(np.float32)) @ X)
    X.data = np.log1p(X.data)
    X = X.tocsc()
    mean = np.asarray(X.mean(axis=0)).ravel()
    var = np.maximum(np.asarray(X.multiply(X).sum(axis=0)).ravel() / X.shape[0] - mean**2, 0.0)
    disp = np.where(technical_gene_mask(g), -np.inf, var / np.maximum(mean, 1e-8))
    keep = {int(i) for i in np.argsort(-disp)[:n_top] if np.isfinite(disp[i])}
    keep |= {int(i) for i in pd.Index(g).get_indexer(np.array(pinned, dtype=object)) if i >= 0}
    ix = ok[np.array(sorted(keep), dtype=int)]
    return ix, np.asarray(genes)[ix].astype(str)


# ---------------------------------------------------------------- foot-skin cells
def all_cells():
    """Topic weights and annotation of every retained cell of GSE165816."""
    return pd.read_parquet(DATA / "cells.parquet")


def foot_cells():
    c = all_cells()
    return c[c.tissue_site.eq("foot")].reset_index(drop=True)


def discovery_cells():
    """The 76,461 cells on which the model was trained."""
    c = all_cells()
    return c[c.role.eq("discovery_foot")].reset_index(drop=True)


def raw(gsm):
    n = np.load(WORK / f"counts/{gsm}_names.npz")
    return sp.load_npz(WORK / f"counts/{gsm}.npz").tocsr(), n["genes"].astype(str)


def panel_counts(sel, panel=PANEL):
    """Counts of the selected foot cells in panel order, and the matching rows of the cell table."""
    out, meta = [], []
    for g, b in sel.groupby("gsm", sort=True):
        X, gn = raw(g)
        out.append(align_panel(X[b.raw_row_0.to_numpy()], gn, panel)[0])
        meta.append(b)
    return sp.vstack(out).tocsr(), pd.concat(meta, ignore_index=True)


def discovery_counts():
    """All genes of the discovery cells, in the order of discovery_cells()."""
    c = discovery_cells()
    genes = list(dict.fromkeys(g for s in dict.fromkeys(c.gsm) for g in raw(s)[1]))
    X = [
        align_panel(raw(s)[0][b.raw_row_0.to_numpy()], raw(s)[1], genes)[0]
        for s, b in c.groupby("gsm", sort=False)
    ]
    return sp.vstack(X).tocsr(), np.array(genes)


# ---------------------------------------------------------------- tests between people
def exact_mw(x, y):
    """Exact two-sided rank test with mid-ranks over all relabellings; returns p and AUC."""
    from scipy.stats import rankdata

    v, n1, n = np.concatenate([x, y]), len(x), len(x) + len(y)
    r2 = np.rint(rankdata(v) * 2).astype(int)  # doubled mid-ranks are whole numbers
    total = r2.sum()
    ways = np.zeros(
        (n1 + 1, total + 1), dtype=object
    )  # ways[k][s]: subsets of size k with doubled rank sum s
    ways[0][0] = 1
    for val in r2:
        for k in range(n1, 0, -1):
            ways[k][val:] = ways[k][val:] + ways[k - 1][: total + 1 - val]
    s_obs, centre = r2[:n1].sum(), n1 * (n - n1) / 2
    u = lambda s2: s2 / 2 - n1 * (n1 + 1) / 2
    far = np.abs(u(np.arange(total + 1)) - centre) >= abs(u(s_obs) - centre) - 1e-12
    return sum(int(c) for c in ways[n1][far]) / comb(n, n1), float(u(s_obs) / (n1 * (n - n1)))


def exact_mean_diff(x, y, chunk=200_000):
    """Exact two-sided test of the difference in means over all relabellings."""
    v, n1, n = np.concatenate([x, y]), len(x), len(x) + len(y)
    total, obs = v.sum(), abs(np.mean(x) - np.mean(y))
    it, hits, seen = itertools.combinations(range(n), n1), 0, 0
    while block := list(itertools.islice(it, chunk)):
        s = v[np.asarray(block)].sum(1)
        hits += int((np.abs(s / n1 - (total - s) / (n - n1)) >= obs - 1e-12).sum())
        seen += len(block)
    return hits / seen


def boot(x, y, f, B=10000, seed=20261226):
    """95% percentile interval; people are resampled within each group."""
    r = np.random.default_rng(seed)
    a = x[r.integers(0, len(x), (B, len(x)))]
    b = y[r.integers(0, len(y), (B, len(y)))]
    return [float(v) for v in np.quantile(f(a, b), [0.025, 0.975])]


def auc_rows(a, b):
    d = a[:, :, None] - b[:, None, :]
    return ((d > 0) + 0.5 * (d == 0)).mean((1, 2))


def contrast(x, y, mean_p=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    p, a = exact_mw(x, y)
    o = dict(n1=len(x), n2=len(y), mean1=x.mean(), mean2=y.mean(), diff=x.mean() - y.mean())
    o |= dict(
        diff_ci=boot(x, y, lambda a, b: a.mean(1) - b.mean(1)), auc=a, auc_ci=boot(x, y, auc_rows), p_rank=p
    )
    if mean_p:
        o["p_mean"] = exact_mean_diff(x, y)
    return o


def group_contrasts(t, cols=("M", "W"), mean_p=False):
    """The three primary contrasts; t has one row per person and a column 'group'."""
    u, h, nh, dm, ns = (t.group.isin(k) for k in (ULCER, ["DFU-H"], ["DFU-NH"], ["DM"], ["H", "DM"]))
    r = []
    for c in cols:
        r.append(dict(readout=c, contrast="healed_vs_not", **contrast(t[c][h], t[c][nh], True)))
        r.append(dict(readout=c, contrast="ulcer_vs_15_intact", **contrast(t[c][u], t[c][ns], mean_p)))
        r.append(dict(readout=c, contrast="ulcer_vs_6_diabetic", **contrast(t[c][u], t[c][dm], mean_p)))
    return pd.DataFrame(r)


def people(f, score="topic_0", cut=CUT, key=("patient_id", "group")):
    """Mean loading M and above-cut fraction W per person."""
    g = f.groupby(list(key))[score]
    return g.agg(M="mean", W=lambda s: (s > cut).mean(), n_fib="size").reset_index()


# ---------------------------------------------------------------- gene sets
def hallmark(name):
    for line in open(HALLMARK):
        p = line.rstrip("\n").split("\t")
        if p[0] == "HALLMARK_" + name:
            return p[2:]
    raise KeyError(name)


def matched_null(prof, genes, mean, det, B=100000, seed=20261226):
    """Share of positive attribution in a gene set, against sets matched on expression and detection deciles."""
    a, ex = prof.clip(lower=0), mean[mean > 0].index
    genes = [g for g in dict.fromkeys(genes) if g in set(ex)]
    c = pd.qcut(mean[ex].rank(method="first"), 10, labels=False) * 10
    c = c + pd.qcut(det[ex].rank(method="first"), 10, labels=False)
    r, pool = np.random.default_rng(seed), {k: a[v.index].to_numpy() for k, v in c.groupby(c)}
    null = np.zeros(B)
    for g in genes:
        null += r.choice(pool[c[g]], B)
    null /= a.sum()
    o = float(a[genes].sum() / a.sum())
    p = float((1 + (null >= o - 1e-12).sum()) / (B + 1))
    return dict(
        n_genes=len(genes),
        share=o,
        matched_median=float(np.median(null)),
        matched_p95=float(np.quantile(null, 0.95)),
        p=p,
    )


def save(obj, name):
    (RES / name).write_text(
        json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    )
