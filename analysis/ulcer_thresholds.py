"""Ulcers against intact foot skin over cell cuts, presence thresholds and threshold-free readouts, with exact tests between people."""

from __future__ import annotations

import json
from math import comb

import numpy as np
import pandas as pd
from common import DATA, RES
from scipy.stats import hypergeom, rankdata

OUT = RES
CELLS = DATA / "cells.parquet"
FROZEN_CUT = 0.18429584801197052
CUTS = [0.05, 0.10, 0.15, FROZEN_CUT, 0.20, 0.30, 0.40, 0.50, 0.60]
PRESENCE = [0.005, 0.01, 0.02, 0.05, 0.10]
TOL = 1e-12


def exact_mw(x, y):
    """Exact two-sided Mann-Whitney with mid-ranks: P(|U - n1 n2 / 2| >= observed) over all relabellings."""
    v = np.concatenate([x, y])
    n1, n = len(x), len(x) + len(y)
    r2 = np.rint(rankdata(v) * 2).astype(int)  # doubled mid-ranks are integers
    total = r2.sum()
    # ways[k][s] = number of size-k subsets with doubled rank sum s
    ways = np.zeros((n1 + 1, total + 1), dtype=object)
    ways[0][0] = 1
    for val in r2:
        for k in range(n1, 0, -1):
            ways[k][val:] = ways[k][val:] + ways[k - 1][: total + 1 - val]
    s_obs = r2[:n1].sum()
    u = lambda s2: s2 / 2 - n1 * (n1 + 1) / 2
    centre = n1 * (n - n1) / 2
    obs = abs(u(s_obs) - centre)
    sums = np.arange(total + 1)
    keep = np.abs(u(sums) - centre) >= obs - TOL
    count = sum(int(c) for c in ways[n1][keep])
    auc = u(s_obs) / (n1 * (n - n1))
    return count / comb(n, n1), float(auc)


def exact_presence(x, y):
    """Exact two-sided test for a binary readout, |difference of proportions| as the statistic."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    n1, n2 = len(x), len(y)
    K = int(x.sum() + y.sum())
    N = n1 + n2
    d = lambda k: k / n1 - (K - k) / n2
    obs = abs(d(int(x.sum())))
    ks = np.arange(max(0, K - n2), min(K, n1) + 1)
    pmf = hypergeom(N, K, n1).pmf(ks)
    return float(pmf[np.abs(d(ks)) >= obs - TOL].sum())


def exact_mean_diff(x, y, chunk=200_000):
    import itertools

    v = np.concatenate([x, y])
    n1, n = len(x), len(x) + len(y)
    obs = abs(x.mean() - y.mean())
    sv = v.sum()
    ge = 0
    total = comb(n, n1)
    it = itertools.combinations(range(n), n1)
    while True:
        block = list(itertools.islice(it, chunk))
        if not block:
            break
        sx = v[np.array(block)].sum(1)
        ge += int(np.sum(np.abs(sx / n1 - (sv - sx) / (n - n1)) >= obs - TOL))
    return ge / total


def patient_table(cells):
    foot = cells[cells.tissue_site.eq("foot")]
    rows = []
    for pid, b in foot.groupby("patient_id"):
        fib = b[b.celltype.eq("fibroblast")].topic_0.to_numpy()
        row = {
            "patient_id": pid,
            "group": b.group.iloc[0],
            "n_cells": len(b),
            "n_fib": len(fib),
            "M": fib.mean(),
            "q75": np.quantile(fib, 0.75),
            "q90": np.quantile(fib, 0.90),
            "F": len(fib) / len(b),
            "S": b.topic_0.mean(),
        }
        for c in CUTS:
            row[f"W_{c:.4f}"] = (fib > c).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    cells = pd.read_parquet(CELLS)
    pt = patient_table(cells)
    pt.to_csv(OUT / "people_readouts.csv", index=False)
    ulcer = pt.group.isin(["DFU-H", "DFU-NH"]).to_numpy()
    intact = pt.group.isin(["H", "DM"]).to_numpy()
    dm = pt.group.eq("DM").to_numpy()
    assert ulcer.sum() == 11 and intact.sum() == 15 and dm.sum() == 6
    wf = f"W_{FROZEN_CUT:.4f}"

    pres = (pt[wf] > 0.02).to_numpy()

    # Cell-cut grid for the above-cut fraction (rank test) and threshold-free summaries.
    grid = []
    for c in CUTS:
        col = f"W_{c:.4f}"
        for name, other in (("ulcer_vs_intact", intact), ("ulcer_vs_diabetic_intact", dm)):
            p, auc = exact_mw(pt.loc[ulcer, col].to_numpy(), pt.loc[other, col].to_numpy())
            grid.append(
                {
                    "readout": "W",
                    "cut": c,
                    "contrast": name,
                    "p": p,
                    "auc": auc,
                    "median_ulcer": float(pt.loc[ulcer, col].median()),
                    "median_other": float(pt.loc[other, col].median()),
                }
            )
    for col in ("M", "q75", "q90", "F", "S"):
        for name, other in (("ulcer_vs_intact", intact), ("ulcer_vs_diabetic_intact", dm)):
            p, auc = exact_mw(pt.loc[ulcer, col].to_numpy(), pt.loc[other, col].to_numpy())
            grid.append(
                {
                    "readout": col,
                    "cut": np.nan,
                    "contrast": name,
                    "p": p,
                    "auc": auc,
                    "median_ulcer": float(pt.loc[ulcer, col].median()),
                    "median_other": float(pt.loc[other, col].median()),
                }
            )
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT / "ulcer_rank_grid.csv", index=False)

    # Presence grid: cell cut x patient-level presence threshold.
    pgrid = []
    for c in CUTS:
        col = f"W_{c:.4f}"
        for tau in PRESENCE:
            pres = (pt[col] > tau).to_numpy()
            for name, other in (("ulcer_vs_intact", intact), ("ulcer_vs_diabetic_intact", dm)):
                pgrid.append(
                    {
                        "cut": c,
                        "tau": tau,
                        "contrast": name,
                        "present_ulcer": int(pres[ulcer].sum()),
                        "present_other": int(pres[other].sum()),
                        "n_other": int(other.sum()),
                        "p": exact_presence(pres[ulcer], pres[other]),
                    }
                )
    pgrid = pd.DataFrame(pgrid)
    pgrid.to_csv(OUT / "ulcer_presence_grid.csv", index=False)

    # Leave one person out at the frozen cut.
    loo = []
    idx = np.flatnonzero(ulcer | intact)
    for drop in idx:
        keep = np.setdiff1d(idx, [drop])
        u = keep[ulcer[keep]]
        i = keep[intact[keep]]
        p_w, auc = exact_mw(pt.loc[u, wf].to_numpy(), pt.loc[i, wf].to_numpy())
        p_m, _ = exact_mw(pt.loc[u, "M"].to_numpy(), pt.loc[i, "M"].to_numpy())
        pres = (pt[wf] > 0.02).to_numpy()
        loo.append(
            {
                "dropped": pt.patient_id[drop],
                "group": pt.group[drop],
                "p_W": p_w,
                "auc_W": auc,
                "p_M": p_m,
                "p_presence": exact_presence(pres[u], pres[i]),
            }
        )
    loo = pd.DataFrame(loo)
    loo.to_csv(OUT / "ulcer_leave_one_out.csv", index=False)

    ui = grid[grid.contrast.eq("ulcer_vs_intact") & grid.readout.eq("W")]
    band = ui[(ui.cut >= 0.10) & (ui.cut <= 0.40)]
    pg = pgrid[pgrid.contrast.eq("ulcer_vs_intact")]
    pband = pg[(pg.cut >= 0.10) & (pg.cut <= 0.40) & (pg.tau >= 0.01) & (pg.tau <= 0.05)]
    summary = {
        "W_rank_ulcer_vs_intact": {"cuts": ui.cut.tolist(), "p": ui.p.tolist(), "auc": ui.auc.tolist()},
        "W_rank_band_0.10_0.40": {
            "n": len(band),
            "n_p_below_0.05": int((band.p < 0.05).sum()),
            "p_min": float(band.p.min()),
            "p_max": float(band.p.max()),
            "auc_min": float(band.auc.min()),
            "auc_max": float(band.auc.max()),
        },
        "presence_band": {
            "n": len(pband),
            "n_p_below_0.05": int((pband.p < 0.05).sum()),
            "p_min": float(pband.p.min()),
            "p_max": float(pband.p.max()),
        },
        "presence_all": {"n": len(pg), "n_p_below_0.05": int((pg.p < 0.05).sum())},
        "threshold_free": grid[grid.readout.isin(["M", "q75", "q90", "F", "S"])].to_dict(orient="records"),
        "ulcer_vs_diabetic_intact_W": grid[
            grid.contrast.eq("ulcer_vs_diabetic_intact") & grid.readout.eq("W")
        ][["cut", "p", "auc"]].to_dict(orient="records"),
        "leave_one_out": {
            "p_W_max": float(loo.p_W.max()),
            "p_W_min": float(loo.p_W.min()),
            "p_presence_max": float(loo.p_presence.max()),
            "p_M_max": float(loo.p_M.max()),
            "auc_W_min": float(loo.auc_W.min()),
            "auc_W_max": float(loo.auc_W.max()),
            "worst_dropped_for_W": str(loo.loc[loo.p_W.idxmax(), "dropped"]),
        },
    }
    (OUT / "ulcer_thresholds.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k != "threshold_free"}, indent=1, default=float))
    print(grid.to_string())


if __name__ == "__main__":
    main()
