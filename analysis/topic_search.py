"""Calibration of the topic search: largest healed/non-healed ratio over 15 topics under all 330 label exchanges,
with cells or patients weighted equally."""

from __future__ import annotations

import itertools
import json

import common
import numpy as np
import pandas as pd
from common import RES

OUT = RES
TOPICS = [f"topic_{k}" for k in range(15)]


def calibrate(sums, counts, healed_obs):
    """sums: patients x topics; counts: patients. Returns per-allocation ratios (allocations x topics)."""
    n = len(counts)
    allocs = [np.array(c) for c in itertools.combinations(range(n), int(healed_obs.sum()))]
    ratios = np.empty((len(allocs), sums.shape[1]))
    for i, a in enumerate(allocs):
        h = np.zeros(n, bool)
        h[a] = True
        ratios[i] = (sums[h].sum(0) / counts[h].sum()) / (sums[~h].sum(0) / counts[~h].sum())
    obs = next(i for i, a in enumerate(allocs) if set(a) == set(np.flatnonzero(healed_obs)))
    return ratios, obs


def summarise(ratios, obs, label):
    best = ratios.max(1)
    observed = ratios[obs]
    winner = int(np.argmax(observed))
    t0 = observed[0]
    return {
        "rule": label,
        "observed_ratios_by_topic": {f"topic_{k}": float(v) for k, v in enumerate(observed)},
        "observed_winner": f"topic_{winner}",
        "observed_winner_ratio": float(observed[winner]),
        "topic0_observed_ratio": float(t0),
        "topic0_rank_among_15": int((observed > t0).sum() + 1),
        "median_best_ratio_under_relabelling": float(np.median(best)),
        "max_calibrated_p_topic0": float((best >= t0 - 1e-12).mean()),
        "topic0_wins_fraction_of_allocations": float((ratios.argmax(1) == 0).mean()),
        "allocations": int(len(ratios)),
    }


def main():
    cells = common.discovery_cells()[TOPICS + ["patient_id", "arm", "celltype"]]
    dfu = cells[cells.arm.isin(["DFU-healer", "DFU-nonhealer"])]
    pts = sorted(dfu.patient_id.unique())
    assert len(pts) == 11
    healed = np.array([dfu.loc[dfu.patient_id.eq(p), "arm"].iloc[0] == "DFU-healer" for p in pts])
    assert healed.sum() == 7
    res = {"patients": len(pts), "cells_per_patient": {p: int((dfu.patient_id == p).sum()) for p in pts}}
    out = []
    for cell_set, frame in (("all cells", dfu), ("fibroblasts", dfu[dfu.celltype.eq("fibroblast")])):
        g = frame.groupby("patient_id")
        sums = g[TOPICS].sum().loc[pts].to_numpy(np.float64)
        counts = g.size().loc[pts].to_numpy(np.float64)
        means = g[TOPICS].mean().loc[pts].to_numpy(np.float64)
        # Cell-weighted: arm means pool cells. Patient-weighted: each patient's mean counts once.
        r_cell, obs = calibrate(sums, counts, healed)
        r_pat, _ = calibrate(means, np.ones(len(pts)), healed)
        out.append({"cell_set": cell_set, **summarise(r_pat, obs, "patient-weighted")})
        out.append({"cell_set": cell_set, **summarise(r_cell, obs, "cell-weighted")})
        pd.DataFrame(r_cell, columns=TOPICS).to_csv(
            OUT / f"topic_search_ratios_{cell_set.replace(' ', '_')}.csv", index_label="allocation"
        )
    res["calibrations"] = out
    (OUT / "topic_search.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame([{k: v for k, v in r.items() if k != "observed_ratios_by_topic"} for r in out]).to_csv(
        OUT / "topic_search.csv", index=False
    )
    for r in out:
        print(
            f"{r['cell_set']:12s} {r['rule']:17s} winner {r['observed_winner']:9s} topic0 ratio {r['topic0_observed_ratio']:.3f} "
            f"(rank {r['topic0_rank_among_15']}) median best {r['median_best_ratio_under_relabelling']:.3f} "
            f"p {r['max_calibrated_p_topic0']:.3f} topic0 wins {r['topic0_wins_fraction_of_allocations']:.3f}"
        )


if __name__ == "__main__":
    main()
