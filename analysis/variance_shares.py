"""Prevalence, within-bin and covariance shares of the variance of the fibroblast mean at the chosen cut."""

from __future__ import annotations

import json

import common
import numpy as np
import pandas as pd
from common import RES

OUT = RES
CUT = 0.18429584801197052


def units(fib, key):
    rows = []
    for u, b in fib.groupby(key):
        y = b.topic_0.to_numpy(np.float64)
        hi = y > CUT
        rows.append(
            {
                "unit": u,
                "arm": b.arm.iloc[0],
                "n": len(y),
                "M": y.mean(),
                "W": hi.mean(),
                "YL": y[~hi].mean() if (~hi).any() else np.nan,
                "YH": y[hi].mean() if hi.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def shares(t, mL, mH):
    W = t.W.to_numpy()
    YL = np.nan_to_num(t.YL.to_numpy(), nan=mL)
    YH = np.nan_to_num(t.YH.to_numpy(), nan=mH)
    A = (1 - W) * mL + W * mH
    R = (1 - W) * (YL - mL) + W * (YH - mH)
    M = t.M.to_numpy()
    assert np.allclose(A + R, M, atol=1e-6)
    v = np.var(A + R)
    return {
        "units": len(t),
        "prevalence": float(np.var(A) / v),
        "within_bin": float(np.var(R) / v),
        "twice_covariance": float(2 * np.cov(A, R, bias=True)[0, 1] / v),
    }


def main():
    cells = common.discovery_cells()[["topic_0", "celltype", "gsm", "patient_id", "arm"]]
    fib = cells[cells.celltype.eq("fibroblast")]
    assert len(fib) == 19410
    y = fib.topic_0.to_numpy(np.float64)
    mL, mH = y[y <= CUT].mean(), y[y > CUT].mean()
    spec, ppl = units(fib, "gsm"), units(fib, "patient_id")
    ulcer = ppl[ppl.arm.isin(["DFU-healer", "DFU-nonhealer"])]
    uf = fib[fib.arm.isin(["DFU-healer", "DFU-nonhealer"])].topic_0.to_numpy(np.float64)
    res = {
        "pooled_bin_means": {"m_L": float(mL), "m_H": float(mH)},
        "specimens_25": shares(spec, mL, mH),
        "people_20": shares(ppl, mL, mH),
        "ulcer_patients_11_pooled_bin_means_all_fibroblasts": shares(ulcer, mL, mH),
        "ulcer_patients_11_bin_means_pooled_within_ulcers": shares(
            ulcer, uf[uf <= CUT].mean(), uf[uf > CUT].mean()
        ),
    }
    (OUT / "variance_shares.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame(
        [{"population": k, **res[k]} for k in res if isinstance(res[k], dict) and "prevalence" in res[k]]
    ).to_csv(OUT / "variance_shares.csv", index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
