"""Naming genes under both references, direct perturbation, Shapley sampling and Hallmark gene sets."""

import time

from common import *
from scipy.stats import spearmanr

t0 = time.time()
NAMES = ["TIMP1", "CHI3L1", "FN1", "LUM", "DCN", "COL3A1"]
E = RES
c = foot_cells()
C, m = panel_counts(c[c.celltype.eq("fibroblast")])
U = library_normalize(C).tocsr()
X = to_gpu(U)
M = frozen_model()
th = theta(M, X)[:, 0]
hi = th > CUT
pos = {g: i for i, g in enumerate(PANEL)}
xin = pd.read_csv(E / "mean_inputs.csv", index_col=0).reindex(PANEL)
low = torch.from_numpy(xin.baseline_low_fibroblasts.to_numpy(np.float32)).to(DEV)
allc = torch.from_numpy(xin.baseline_all_cells.to_numpy(np.float32)).to(DEV)
ref = X[torch.from_numpy(np.flatnonzero(~hi & m.role.eq("discovery_foot").to_numpy())).to(DEV)].mean(0)
assert float((ref - low).abs().max()) < 1e-6
Xh = X[torch.from_numpy(np.flatnonzero(hi)).to(DEV)]
base_mean = float(th[hi].mean())
print("high cells", len(Xh), "mean", round(base_mean, 4))
prof = pd.DataFrame(
    {"ig_low": ig(M, Xh, low[None]).mean(0), "ig_all": ig(M, Xh, allc[None]).mean(0)}, index=PANEL
)
stored = pd.read_csv(E / "attribution_high_fibroblasts.csv", index_col=0).iloc[:, 0].reindex(PANEL)
print("max difference from stored attribution", float((prof.ig_low - stored).abs().max()))
assert (prof.ig_low - stored).abs().max() < 1e-5
print("IG done", round(time.time() - t0))
# Shapley sampling: the first layer is linear, so a gene order becomes a cumulative sum over its hidden contributions
W, b = M.encoder.net[0].weight, M.encoder.net[0].bias


def tail(h):
    for l in list(M.encoder.net)[1:]:
        h = l(h)
    return torch.softmax(M.encoder.fc_mu(h), -1)[..., 0]


def shapley(X_, base, pairs=10, seed=20261226):
    g = torch.Generator(device=DEV).manual_seed(seed)
    G = X_.shape[1]
    tot = torch.zeros(pairs, G, device=DEV, dtype=torch.float64)
    h0 = base @ W.T + b
    f0, fx, err = tail(h0[None])[0], tail(X_ @ W.T + b), 0.0
    with torch.inference_mode():
        for i in range(X_.shape[0]):
            d = X_[i] - base
            nz = torch.nonzero(d).ravel()
            for k in range(pairs):
                p = nz[torch.randperm(len(nz), generator=g, device=DEV)]
                for q in (p, p.flip(0)):
                    f = torch.cat([f0[None], tail(h0 + torch.cumsum(d[q, None] * W.T[q], 0))])
                    tot[k].index_add_(0, q, (f[1:] - f[:-1]).double())
                    err = max(err, abs(float(f[-1] - fx[i])))
    return (tot / (2 * X_.shape[0])).cpu().numpy(), err


n = int(sys.argv[1]) if len(sys.argv) > 1 else len(Xh)
S, err = shapley(Xh[:n], low)
prof["shapley_low"] = S.mean(0)
prof["shapley_se_over_orders"] = S.std(0, ddof=1) / np.sqrt(len(S))
print("Shapley cells", n, "completeness error", err, "s", round(time.time() - t0))
rk = (
    prof[["ig_low", "ig_all", "shapley_low"]]
    .rank(ascending=False, method="min")
    .astype(int)
    .add_suffix("_rank")
)
out = prof.join(rk)
out["decoder_rank"] = pd.Series(BETA[0], PANEL).rank(ascending=False).astype(int)
out.to_csv(RES / "attribution_genes.csv")
u = prof.sort_values("ig_low", ascending=False).index
v = prof.sort_values("shapley_low", ascending=False).index
lead = sorted(set(u[:200]) | set(v[:200]))
agree = dict(
    spearman_top200_ig=float(spearmanr(prof.ig_low[u[:200]], prof.shapley_low[u[:200]])[0]),
    spearman_union=float(spearmanr(prof.ig_low[lead], prof.shapley_low[lead])[0]),
    top12_shared=len(set(u[:12]) & set(v[:12])),
    top20_shared=len(set(u[:20]) & set(v[:20])),
    top12_ig=list(u[:12]),
    top12_shapley=list(v[:12]),
    completeness_error=err,
    cells=n,
)
print(json.dumps(agree, indent=1))
print(out.loc[NAMES].round(5).to_string())


def change(genes, how, renorm=True):
    Z = Xh.clone()
    ix = [pos[g] for g in genes]
    Z[:, ix] = low[ix] if how == "reference" else 0.0
    if renorm:
        Z = Z / Z.sum(1, keepdim=True)
    t = theta(M, Z)[:, 0]
    return dict(
        genes="+".join(genes),
        set_to=how,
        renormalised=renorm,
        change=float(t.mean() - base_mean),
        still_above=float((t > CUT).mean()),
    )


P = [
    change(g, h, r)
    for g in [[x] for x in NAMES]
    + [["COL3A1", "DCN", "LUM"], ["TIMP1", "CHI3L1"], ["TIMP1", "CHI3L1", "MMP1", "MMP3"]]
    for h in ("reference", "zero")
    for r in (True, False)
]
P = pd.DataFrame(P)
P.to_csv(RES / "perturbation.csv", index=False)
print(P[P.renormalised].round(4).to_string())
mean = pd.Series(np.asarray(U.mean(0)).ravel(), PANEL)
det = pd.Series(np.asarray((C > 0).mean(0)).ravel(), PANEL)
up = xin.mean_input_fibroblast_high > xin.baseline_low_fibroblasts
ui = pd.read_csv(E / "attribution_ulcer_minus_intact.csv", index_col=0).iloc[:, 0].reindex(PANEL)
r5 = []
for k, a in (
    ("high_raised", prof.ig_low.where(up, 0)),
    ("high_all", prof.ig_low),
    ("ulcer_minus_intact", ui),
    ("shapley_raised", prof.shapley_low.where(up, 0)),
    ("high_raised_allcell_ref", prof.ig_all.where(up, 0)),
):
    for s in ("INFLAMMATORY_RESPONSE", "TNFA_SIGNALING_VIA_NFKB", "EPITHELIAL_MESENCHYMAL_TRANSITION"):
        g = hallmark(s)
        r5.append(dict(profile=k, gene_set=s, **matched_null(a, g, mean, det)))
        g1 = [x for x in g if x not in ("TIMP1", "CHI3L1")]
        if len(g1) < len(g):
            r5.append(
                dict(profile=k, gene_set=s + " (without TIMP1, CHI3L1)", **matched_null(a, g1, mean, det))
            )
r5 = pd.DataFrame(r5)
r5.to_csv(RES / "gene_sets.csv", index=False)
print(r5.round(5).to_string())
j = P[P.genes.eq("COL3A1+DCN+LUM") & P.renormalised].set_index("set_to").change.to_dict()
save(
    dict(high_cells=len(Xh), mean_loading=base_mean, agreement=agree, joint_change=j),
    "attribution_checks.json",
)
print("s", round(time.time() - t0))
