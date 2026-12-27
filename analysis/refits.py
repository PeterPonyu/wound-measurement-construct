"""Fifteen fits without the people being scored, and eleven fits with other seeds, likelihood or KL weight.
Usage: refits.py <worker> <workers> [steps]"""

import time

from common import *

w, n = int(sys.argv[1]), int(sys.argv[2])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 40000
torch.set_num_threads(2)
OUT = WORK / ("fits" if steps == 40000 else "fits_smoke")
OUT.mkdir(exist_ok=True)


def folds():
    c = discovery_cells()[["patient_id", "group"]].drop_duplicates().sort_values("patient_id")
    r = np.random.default_rng(20261226)
    f = {}
    k = 0
    for g in ("DFU-H", "DFU-NH", "H"):
        for p in r.permutation(c[c.group.eq(g)].patient_id.to_numpy()):
            f[p] = k % 5
            k += 1
    return f


JOBS = [
    ("choices", v, s)
    for s in range(3)
    for v in ("base", "multinomial", "kl0.001", "kl0.1")
    if not (v == "base" and s == 0)
] + [("unseen", f"fold{f}", s) for f in range(5) for s in range(3)]
if __name__ == "__main__":
    F = folds()
    cells = discovery_cells()
    counts, genes = discovery_counts()
    foot = foot_cells()
    dm = foot[foot.role.eq("dm_foot")]
    fib, ids = cells.celltype.eq("fibroblast").to_numpy(), cells.patient_id.to_numpy()
    X = key = None
    for a, v, s in JOBS[w::n]:
        out = OUT / f"{a}_{v}_{s}.json"
        if out.exists():
            continue
        t0 = time.time()
        fold = int(v[4:]) if a == "unseen" else -1
        train = np.array([F[p] != fold for p in ids])
        if key != fold:
            X = Xd = None
            torch.cuda.empty_cache()
            if fold >= 0:
                ix, panel = select_genes(counts, genes, train)
            else:
                panel = PANEL
                ix = pd.Index(genes).get_indexer(PANEL)
                assert (ix >= 0).all()
            C = counts[:, ix]
            lib = np.asarray(C.sum(1)).ravel()
            X = to_gpu(library_normalize(C))
            Cd, md = panel_counts(dm, panel)
            Xd = to_gpu(library_normalize(Cd))
            key = fold
        Xt = X if fold < 0 else X[torch.from_numpy(np.flatnonzero(train)).to(DEV)]
        m, tr = fit(
            Xt,
            seed=s,
            steps=steps,
            kl=float(v[2:]) if v.startswith("kl") else 0.01,
            loss="multinomial" if v == "multinomial" else "proportion",
            lib=lib[train],
        )
        del Xt
        k, r, bk, br = match0(beta(m), panel)
        T, Td = theta(m, X), theta(m, Xd)
        cut = gmm_midpoint(T[fib & train, k])
        al = pd.concat(
            [
                cells[["patient_id", "group", "celltype"]].assign(y=T[:, k], train=train),
                md[["patient_id", "group", "celltype"]].assign(y=Td[:, k], train=False),
            ]
        )
        pt = people(al[al.celltype.eq("fibroblast")], "y", cut, ("patient_id", "group", "train"))
        rec = dict(
            analysis=a,
            variant=v,
            seed=s,
            steps=steps,
            topic=k,
            match_r=r,
            best_topic=bk,
            best_r=br,
            cut=cut,
            panel_genes=len(panel),
            panel_shared=len(set(panel) & set(PANEL)),
            train_people=int(len(set(ids[train]))),
            held=sorted(set(ids[~train])),
            loss=tr,
            seconds=time.time() - t0,
            people=pt.to_dict("records"),
            top12=[str(g) for g in np.asarray(panel)[np.argsort(-beta(m)[k])[:12]]],
        )
        np.savez(OUT / f"{a}_{v}_{s}.npz", theta=T, theta_dm=Td, beta=beta(m).astype(np.float32), panel=panel)
        torch.save(m.state_dict(), OUT / f"{a}_{v}_{s}.pt")
        out.write_text(json.dumps(rec, default=float))
        print(a, v, s, f"match r {r:.3f} cut {cut:.3f} {rec['seconds']:.0f}s", flush=True)
