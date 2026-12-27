"""Thin all 33 foot specimens to equal depth, or to fixed fractions, and rerun quality control, gate and projection (three seeds)."""

from concurrent.futures import ProcessPoolExecutor

from common import *

SEEDS = (20260925, 20260926, 20260927)
RULES = ("none", "matched", 0.75, 0.5, 0.25, 0.1)


def work(a):
    torch.set_num_threads(1)
    gsm, p, g, match = a
    X, gn = raw(gsm)
    R = load_marker_reference()
    m = frozen_model("cpu")
    o = []
    for rule in RULES:
        r = 1.0 if rule == "none" else match if rule == "matched" else rule
        for s in SEEDS[:1] if rule == "none" else SEEDS:
            Y = thin_counts(X, r, s, gsm)
            keep, *_ = qc_metrics(Y, gn)
            Y = Y[np.flatnonzero(keep)]
            lab, _, _ = frozen_gate(Y, gn, R)
            fb = np.flatnonzero(lab == "fibroblast")
            t, ok = project_panel(align_panel(Y[fb], gn, PANEL)[0], m, "cpu", 1024)
            t = t[ok, 0]
            o.append(
                dict(
                    gsm=gsm,
                    patient_id=p,
                    group=g,
                    rule=str(rule),
                    seed=s,
                    rate=r,
                    cells=Y.shape[0],
                    n_fib=len(t),
                    s=float(t.sum()),
                    h=int((t > CUT).sum()),
                    umi=float(np.median(np.asarray(Y[fb].sum(1)).ravel())) if len(fb) else np.nan,
                )
            )
    return o


if __name__ == "__main__":
    c = foot_cells()
    med = c[c.celltype.eq("fibroblast")].groupby("gsm").library_size.median()
    T = med.min()
    q = c.drop_duplicates("gsm")
    jobs = sorted(
        [
            (a, b, g, min(1.0, T / med[a]))
            for a, b, g in q[["gsm", "patient_id", "group"]].itertuples(index=False)
        ],
        key=lambda j: -(c.gsm == j[0]).sum(),
    )
    with ProcessPoolExecutor(12) as ex:
        d = pd.DataFrame([r for o in ex.map(work, jobs) for r in o])
    d.to_csv(RES / "matched_depth_specimens.csv", index=False)
    out = []
    for (rule, s), b in d.groupby(["rule", "seed"]):
        p = b.groupby(["patient_id", "group"], as_index=False)[["n_fib", "s", "h", "cells"]].sum()
        p["M"] = p.s / p.n_fib
        p["W"] = p.h / p.n_fib
        out.append(
            group_contrasts(p).assign(
                rule=rule,
                seed=s,
                fib=int(p.n_fib.sum()),
                cells=int(p.cells.sum()),
                umi_min=b.umi.min(),
                umi_max=b.umi.max(),
            )
        )
    r = pd.concat(out)
    r.to_csv(RES / "matched_depth_contrasts.csv", index=False)
    print(
        r[r.contrast.ne("healed_vs_not")]
        .groupby(["readout", "contrast", "rule"])
        .agg(auc_min=("auc", "min"), auc_max=("auc", "max"), p_min=("p_rank", "min"), p_max=("p_rank", "max"))
        .round(4)
        .to_string()
    )
    h = r[r.contrast.eq("healed_vs_not")]
    print(
        h.groupby(["readout", "rule"])
        .agg(d_min=("diff", "min"), d_max=("diff", "max"), p_min=("p_mean", "min"), p_max=("p_mean", "max"))
        .round(4)
        .to_string()
    )
    print(r.groupby("rule")[["fib", "cells", "umi_min", "umi_max"]].first().round(0).to_string())
