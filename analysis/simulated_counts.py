"""Check 2 on counts with known driver genes: 20 fits.
Usage: simulated_counts.py <worker> <workers> [steps]"""

import time

from common import *
from scipy.stats import spearmanr

w, n = int(sys.argv[1]), int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
pilot = steps != 40000
OUT = WORK / "sim"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)


def make(kind, strong, seed, G=2000, L=8, nc=3000):
    """Lineage 0 has 20 constant high genes and 20 drivers whose expression follows s. 'faint': far below the constant genes; 'weak': below them on average; 'strong': above them."""
    r = np.random.default_rng(
        [20261226, 2, seed, kind == "two_state", ["faint", "weak", "strong"].index(strong)]
    )
    b = np.exp(r.normal(0, 1.2, G))
    b /= b.sum()
    P = np.tile(b, (L, 1))
    ix = r.permutation(G)
    con, drv = ix[:20], ix[20:40]
    for l in range(1, L):
        P[l, ix[40 + 50 * l : 90 + 50 * l]] *= 8
    lin = np.repeat(np.arange(L), nc)
    s = (
        1 / (1 + np.exp(-r.normal(-1, 1.2, nc)))
        if kind == "continuous"
        else np.where(r.random(nc) < 0.3, 0.9, 0.1)
    )
    Q = P / P.sum(1, keepdims=True)
    lo, hi, cn = {
        "faint": (0.0002, 0.0025, 0.01),
        "weak": (0.002, 0.02, 0.01),
        "strong": (0.002, 0.02, 0.005),
    }[strong]
    F = np.tile(Q[0], (nc, 1))
    F[:, con] = cn
    F[:, drv] = lo + (hi - lo) * s[:, None]
    rest = np.ones(G, bool)
    rest[np.r_[con, drv]] = False
    F[:, rest] *= (1 - F[:, ~rest].sum(1, keepdims=True)) / F[:, rest].sum(1, keepdims=True)
    N = np.maximum(r.lognormal(np.log(1000), 0.5, L * nc), 100).astype(int)
    C = np.empty((L * nc, G), np.float32)
    C[:nc] = np.vstack([r.multinomial(k, p) for k, p in zip(N[:nc], F / F.sum(1, keepdims=True))])
    for l in range(1, L):
        q = Q[l] / Q[l].sum()
        C[l * nc : (l + 1) * nc] = r.multinomial(N[l * nc : (l + 1) * nc], q)
    return C / C.sum(1, keepdims=True), lin, s, con, drv


J = [
    (k, l, s)
    for s in range(4)
    for l, q in (("faint", 3), ("weak", 4), ("strong", 3))
    for k in ("continuous", "two_state")
    if s < q
]
J = [("continuous", "strong", 99)] if pilot else J
assert pilot or len(J) == 20
for kind, strong, seed in J[w::n]:
    f = OUT / f"{'pilot_' if pilot else ''}{kind}_{strong}_{seed}.json"
    if f.exists() and not pilot:
        continue
    t0 = time.time()
    P, lin, s, con, drv = make(kind, strong, seed)
    X = to_gpu(P)
    m, tr = fit(X, seed=seed, steps=steps)
    T = theta(m, X[:3000])
    rho = np.nan_to_num([spearmanr(T[:, k], s)[0] for k in range(15)])
    k = int(np.argmax(rho))
    y = T[:, k]
    cut = gmm_midpoint(y)
    h = y > cut
    b = beta(m)[k]
    A = ig(
        m,
        X[:3000][torch.from_numpy(np.flatnonzero(h)).to(DEV)],
        X[:3000][torch.from_numpy(np.flatnonzero(~h)).to(DEV)].mean(0)[None],
        k,
    ).mean(0)
    dec, att = np.argsort(-b)[:10], np.argsort(-A)[:10]
    D, K = set(drv), set(con)
    r = dict(
        kind=kind,
        drivers=strong,
        seed=seed,
        topic=k,
        rho_true=float(rho[k]),
        n_high=int(h.sum()),
        decoder_drivers=len(D & set(dec)) / 10,
        attribution_drivers=len(D & set(att)) / 10,
        decoder_constant=len(K & set(dec)) / 10,
        attribution_constant=len(K & set(att)) / 10,
        decoder_top20_recall=len(D & set(np.argsort(-b)[:20])) / 20,
        attribution_top20_recall=len(D & set(np.argsort(-A)[:20])) / 20,
        seconds=time.time() - t0,
    )
    f.write_text(json.dumps(r, default=float))
    print(r, flush=True)
