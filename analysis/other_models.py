"""The four checks on two other kinds of model of the same cells: latent Dirichlet allocation and non-negative
matrix factorization, each with 15 programmes. Usage: other_models.py <topic|lda|nmf> <seed> [fit], or: other_models.py table"""

import warnings

from common import *

sys.path.insert(0, str(ROOT))
import checks

warnings.filterwarnings("ignore")
OUT = WORK / "other_models"
OUT.mkdir(exist_ok=True)
NAMES = ["TIMP1", "CHI3L1", "FN1", "LUM", "DCN", "COL3A1"]
K, CELLS = 15, 300


def solve(b, gram, sweeps=200):
    """Non-negative least squares by coordinate descent for many right-hand sides."""
    h = torch.zeros_like(b)
    for _ in range(sweeps):
        for k in range(K):
            h[:, k] = (h[:, k] + (b[:, k] - h @ gram[k]) / gram[k, k]).clamp(min=0)
    return h


class Saved:
    def store(self, path):
        np.savez_compressed(path, **vars(self))
        return self

    def read(self, path):
        z = np.load(path)
        vars(self).update({k: z[k] for k in z.files})
        return self


class Factorization(Saved):
    """Counts per 10,000, each gene divided by its standard deviation, Frobenius loss."""

    def fit(self, C, seed):
        from sklearn.decomposition import NMF

        X = library_normalize(C) * 1e4
        sd = np.sqrt(np.asarray(X.multiply(X).mean(0)).ravel() - np.asarray(X.mean(0)).ravel() ** 2)
        self.scale = np.where(sd > 0, sd, 1).astype(np.float32)
        X = sp.csr_matrix(X @ sp.diags(1 / self.scale)).astype(np.float32)
        self.H = NMF(K, init="random", random_state=seed, max_iter=400, tol=1e-4).fit(X).components_
        self.weights = self.H * self.scale
        self.weights = self.weights / self.weights.sum(1, keepdims=True)
        return self

    def usage(self, x):
        """x: cells by genes, proportions."""
        H = torch.as_tensor(self.H, dtype=torch.float32, device=DEV)
        s = torch.as_tensor(self.scale, device=DEV)
        return self._share((x * 1e4 / s) @ H.T, H)

    def _share(self, b, H):
        size = torch.as_tensor((self.H * self.scale).sum(1), dtype=torch.float32, device=DEV)
        h = solve(b, H @ H.T) * size  # counts explained by each programme
        return h / h.sum(1, keepdim=True).clamp(min=1e-12)

    def occlude(self, x, ref, lib, k, batch=25):
        """Mean change of the share of programme k when one gene at a time is set to its reference."""
        H = torch.as_tensor(self.H, dtype=torch.float32, device=DEV)
        s = torch.as_tensor(self.scale, device=DEV)
        out = torch.zeros(x.shape[1], device=DEV)
        base = self.usage(x)[:, k]
        for i in range(0, len(x), batch):
            v = x[i : i + batch]
            b = ((v * 1e4 / s) @ H.T)[:, None] + ((ref - v) * 1e4 / s)[:, :, None] * H.T[None]
            h = self._share(b.reshape(-1, K), H)[:, k].reshape(len(v), -1)
            out += (base[i : i + batch, None] - h).sum(0)
        return out / len(x)


class Allocation(Saved):
    """Counts, variational inference (scikit-learn, online updates)."""

    def fit(self, C, seed):
        from sklearn.decomposition import LatentDirichletAllocation as LDA

        m = LDA(K, learning_method="online", batch_size=2048, max_iter=10, random_state=seed, n_jobs=6).fit(C)
        self.E, self.prior = m.exp_dirichlet_component_, float(m.doc_topic_prior_)
        self.weights = m.components_ / m.components_.sum(1, keepdims=True)
        return self

    def _infer(self, n, B, extra=None, sweeps=100):
        """n: rows by genes counts; extra: one further (gene column, count) per row that replaces n there."""
        g = torch.ones(len(n), K, device=DEV)
        for _ in range(sweeps):
            e = torch.exp(torch.digamma(g) - torch.digamma(g.sum(1, keepdim=True)))
            r = n / (e @ B + 1e-30)
            s = r @ B.T
            if extra is not None:
                Bg, dn = extra  # weights of the occluded gene, change of its count
                s = s + (dn / ((e * Bg).sum(1) + 1e-30))[:, None] * Bg
            g = float(self.prior) + e * s
        return g / g.sum(1, keepdim=True)

    def usage(self, x, lib):
        B = torch.as_tensor(self.E, dtype=torch.float32, device=DEV)
        return self._infer(x * lib[:, None], B)

    def occlude(self, x, ref, lib, k):
        B = torch.as_tensor(self.E, dtype=torch.float32, device=DEV)
        out = torch.zeros(x.shape[1], device=DEV)
        for v, l in zip(x, lib):
            nz = torch.nonzero(v).ravel()
            base = self._infer((v * l)[None], B)[0, k]
            n = (v[nz] * l)[None].expand(x.shape[1], -1)
            out += base - self._infer(n, B[:, nz], (B.T, (ref - v) * l), 60)[:, k]
        return out / len(x)


class Reference(Saved):
    """The trained topic model of this package."""

    def fit(self, C, seed):
        self.weights = BETA
        return self

    def usage(self, x):
        return torch.softmax(frozen_model().encoder(x)[0], -1)

    def occlude(self, x, ref, lib, k):
        e = frozen_model().encoder
        first, rest = e.net[0], e.net[1:]
        out = torch.zeros(x.shape[1], device=DEV)
        share = lambda h: torch.softmax(e.fc_mu(rest(h)), -1)[:, k]
        for v in x:
            h = first(v[None])
            out += share(h) - share(h + (ref - v)[:, None] * first.weight.T)
        return out / len(x)


KINDS = dict(topic=Reference, lda=Allocation, nmf=Factorization)


def table():
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))]
    t = pd.DataFrame(rows).sort_values(
        ["model", "seed"], key=lambda s: s.map({"topic": 0, "lda": 1, "nmf": 2}) if s.name == "model" else s
    )
    t.to_csv(RES / "other_models.csv", index=False)
    genes = [
        pd.read_csv(OUT / f"{r.model}_{r.seed}_genes.csv", index_col=0).add_prefix(f"{r.model}_{r.seed}_")
        for r in t.itertuples()
    ]
    pd.concat(genes, axis=1).round(7).to_csv(RES / "other_models_genes.csv", index_label="gene")
    print(t.T.to_string())


def healing_family(P, y, k):
    """Largest |AUC - 0.5| over the 15 programmes and that of programme k, with p over the 330 exchanges of patients."""
    R = P.rank().to_numpy()
    H = np.array([np.isin(np.arange(11), q) for q in itertools.combinations(range(11), 7)])
    far = lambda h: np.abs((h @ R - 28) / 28 - 0.5)
    seen, null = far(y[None])[0], far(H).max(1)
    p = lambda j: float((null >= seen[j] - 1e-9).mean())
    j = int(seen.argmax())
    return j, float((y @ R[:, j] - 28) / 28), p(j), p(k)


def main(kind, seed, only_fit=False):
    C, m = panel_counts(foot_cells())
    train = m.role.eq("discovery_foot").to_numpy()
    lib = np.asarray(C.sum(1)).ravel().astype(np.float32)
    model, path = KINDS[kind](), OUT / f"{kind}_{seed}_model.npz"
    if not path.exists():
        model.fit(C[np.flatnonzero(train)], seed).store(path)
    if only_fit:
        return
    model.read(path)
    U, th = library_normalize(C), []
    for s in range(0, len(lib), 2048):
        x = to_gpu(U[s : s + 2048])
        a = (x, torch.as_tensor(lib[s : s + 2048], device=DEV)) if kind == "lda" else (x,)
        th.append(model.usage(*a).cpu().numpy())
    th = np.vstack(th)
    fib = m.celltype.eq("fibroblast").to_numpy()
    r = match_topics(BETA, model.weights)[0][0]  # the counterpart of topic 0, by gene weights
    k = int(r.argmax())
    o = dict(model=kind, seed=seed, programme=k, r_weights=float(r[k]))
    o["rho_cells"] = float(pd.Series(th[fib, k]).corr(m.topic_0[fib].reset_index(drop=True), "spearman"))
    lineage = (
        pd.Series(th[train, k]).groupby(m.celltype[train].to_numpy()).mean().sort_values(ascending=False)
    )
    o |= dict(
        top_lineage=lineage.index[0],
        top_lineage_mean=float(lineage.iloc[0]),
        fibroblast_mean=float(lineage["fibroblast"]),
    )
    # check 1
    f = m[fib].assign(v=th[fib, k].astype(np.float64))
    d = f[f.role.eq("discovery_foot")]
    cut = gmm_midpoint(d.v)
    o |= dict(cut=cut, prevalence_share=float(checks.decompose(d.v, d.patient_id, cut).prevalence.iloc[0]))
    # check 2
    high, rows = d.v.to_numpy() > cut, np.flatnonzero(fib & train)
    Xd = library_normalize(C[rows])
    ref = to_gpu(Xd[np.flatnonzero(~high)].mean(0)).ravel()
    pick = np.random.default_rng(20261226).choice(np.flatnonzero(high), min(CELLS, high.sum()), replace=False)
    lo = torch.as_tensor(lib[rows][pick], device=DEV)
    eff = pd.Series(model.occlude(to_gpu(Xd[pick]), ref, lo, k).cpu().numpy(), PANEL)
    w = pd.Series(model.weights[k], PANEL)
    re, rw = eff.rank(ascending=False).astype(int), w.rank(ascending=False).astype(int)
    pd.DataFrame(dict(effect=eff, weight=w)).to_csv(OUT / f"{kind}_{seed}_genes.csv")
    top = list(rw[rw <= 50].index)
    o |= dict(
        above_cut_mean=float(d.v[high].mean()),
        shared_top50=len(set(re[re <= 50].index) & set(top)),
        top50_that_lower=int((eff[top] < 0).sum()),
    )
    o |= dict(top_weights=" ".join(w.nlargest(8).index), top_effects=" ".join(eff.nlargest(8).index))
    o |= {f"{g}_weight_rank": int(rw[g]) for g in NAMES} | {f"{g}_effect_rank": int(re[g]) for g in NAMES}
    # check 3
    for unit in ("gsm", "patient_id"):
        c = contrast(*(f[f.group.eq(q)].groupby(unit).v.mean() for q in ("DFU-H", "DFU-NH")), True)
        o |= {f"healing_{unit}_{q}": c[q] for q in ("diff", "diff_ci", "auc", "p_rank", "p_mean")}
    p = f.groupby(["patient_id", "group"]).v.mean().reset_index()
    a = p.v[p.group.isin(ULCER)]
    for name, b in (("15", p.v[~p.group.isin(ULCER)]), ("6", p.v[p.group.eq("DM")])):
        c = contrast(a, b)
        o |= {f"ulcer_{name}_auc": c["auc"], f"ulcer_{name}_p": c["p_rank"]}
    # check 4: the search by ratio, and all programmes by rank, in all cells and in fibroblasts
    u = m.group.isin(ULCER).to_numpy()
    c = checks.calibrate(th[u], m.patient_id[u], m.group[u], "DFU-H")
    o |= {f"search_{q}": v for q, v in c.items()}
    o["search_top_genes"] = " ".join(PANEL[np.argsort(-model.weights[c["programme"]])[:8]])
    for label, s in (("all", u), ("fibroblasts", u & fib)):
        P = pd.DataFrame(th[s]).groupby(m.patient_id[s].to_numpy()).mean()
        y = m[s].groupby("patient_id").group.first()[P.index].eq("DFU-H").to_numpy()
        q, auc, best, own = healing_family(P, y, k)
        o |= {f"family_{label}_best": q, f"family_{label}_best_auc": auc, f"family_{label}_best_p": best}
        o[f"family_{label}_p"] = own
        o[f"family_{label}_genes"] = " ".join(PANEL[np.argsort(-model.weights[q])[:8]])
    (OUT / f"{kind}_{seed}.json").write_text(json.dumps(o, indent=1, default=lambda v: v.tolist()))
    return model, Xd, lib[rows], pick, ref, k, eff


if __name__ == "__main__":
    table() if sys.argv[1] == "table" else main(sys.argv[1], int(sys.argv[2]), "fit" in sys.argv)
