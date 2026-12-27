"""Planning scenarios for a healing study: normal approximation and resampling of the 11 patients."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from common import RES
from scipy.stats import mannwhitneyu, norm

SRC = RES / "people_readouts.csv"
OUT = RES
READOUTS = {"M": "M", "W_0.1843": "W"}
NS = [10, 15, 20, 25, 30, 40, 50, 60, 80, 100]


def n_normal(delta, s1, s2, alpha=0.05, power=0.80):
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(z**2 * (s1**2 + s2**2) / delta**2))


def main():
    d = pd.read_csv(SRC)
    d["arm"] = d.group.map({"DFU-H": "DFU-healer", "DFU-NH": "DFU-nonhealer"})
    d = d[d.arm.isin(["DFU-healer", "DFU-nonhealer"])]
    assert (d.arm == "DFU-healer").sum() == 7 and (d.arm == "DFU-nonhealer").sum() == 4
    rng = np.random.default_rng(20261103)
    res = {"readouts": {}}
    for col, short in READOUTS.items():
        h = d.loc[d.arm.eq("DFU-healer"), col].to_numpy()
        n = d.loc[d.arm.eq("DFU-nonhealer"), col].to_numpy()
        delta, s1, s2 = h.mean() - n.mean(), h.std(ddof=1), n.std(ddof=1)
        boot = []
        for _ in range(4000):
            hb, nb = rng.choice(h, len(h)), rng.choice(n, len(n))
            db, a, b = hb.mean() - nb.mean(), hb.std(ddof=1), nb.std(ddof=1)
            if db > 0 and a + b > 0:
                boot.append(n_normal(db, a, b))
        boot = np.array(boot)
        power = {}
        for m in NS:
            hits = 0
            for _ in range(4000):
                hb, nb = rng.choice(h, m), rng.choice(n, m)
                if np.ptp(np.concatenate([hb, nb])) == 0:
                    continue
                hits += mannwhitneyu(hb, nb, alternative="two-sided").pvalue < 0.05
            power[m] = hits / 4000
        first80 = next((m for m in NS if power[m] >= 0.80), None)
        res["readouts"][short] = {
            "difference": float(delta),
            "sd_healed": float(s1),
            "sd_nonhealed": float(s2),
            "n_per_group_normal": n_normal(delta, s1, s2),
            "n_per_group_normal_bootstrap_quartiles": [int(np.quantile(boot, q)) for q in (0.25, 0.5, 0.75)],
            "bootstrap_draws_with_positive_difference": int(len(boot)),
            "resampling_mann_whitney_power": power,
            "resampling_first_n_per_group_reaching_0.80": first80,
        }
    (OUT / "planning.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
