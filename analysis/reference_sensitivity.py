"""Leading attributed genes when people are weighted equally or the reference is intact skin."""

from __future__ import annotations

import json
import re
import tarfile

import common
import numpy as np
import pandas as pd
import torch
from common import DATA, FOOT_TAR, MODEL, RES, library_normalize
from scipy.stats import spearmanr

OUT = RES
FROZEN_CUT = 0.18429584801197052
MARKERS = ["MMP1", "MMP3", "MMP11", "HIF1A", "CHI3L1", "TNFAIP6"]
KEY_GENES = [
    "TIMP1",
    "CHI3L1",
    "MMP1",
    "MMP3",
    "TNFAIP6",
    "CFD",
    "APOD",
    "CXCL14",
    "COL1A1",
    "COL1A2",
    "COL3A1",
    "DCN",
    "LUM",
    "FN1",
]
MIN_HIGH = 10


import acute_attribution

integrated_gradients = acute_attribution.integrated_gradients


def discovery_fibroblasts(panel):
    proj = pd.read_parquet(DATA / "cells.parquet")
    proj = proj[proj.tissue_site.eq("foot")].set_index("reconstructed_raw_cell_id")
    wanted = set(proj.gsm.unique())
    xs, metas = [], []
    with tarfile.open(FOOT_TAR, "r") as archive:
        members = [
            (re.search(r"GSM\d+", m.name).group(), m)
            for m in sorted(archive.getmembers(), key=lambda m: m.name)
            if m.isfile() and re.search(r"GSM\d+", m.name) and re.search(r"GSM\d+", m.name).group() in wanted
        ]
        assert len(members) == 33
        for gsm, member in members:
            counts, genes, barcodes, _ = common.read_count_member(
                archive.extractfile(member).read(), member.name.endswith(".gz"), 256, None
            )
            keep, *_ = common.qc_metrics(counts, genes)
            counts, barcodes = counts[keep], barcodes[keep]
            meta = proj.loc[np.array([f"{gsm}:{b}" for b in barcodes])]
            fib = np.flatnonzero(meta.celltype.to_numpy(str) == "fibroblast")
            xs.append(
                library_normalize(common.align_panel(counts[fib], genes, panel)[0])
                .toarray()
                .astype(np.float32)
            )
            metas.append(
                meta.iloc[fib][["gsm", "patient_id", "group", "role", "topic_0"]].reset_index(drop=True)
            )
    return np.vstack(xs), pd.concat(metas, ignore_index=True)


def person_mean(attr, persons, keep):
    return np.vstack([attr[persons == p].mean(0) for p in keep]).mean(0)


def ranks(s):
    return s.rank(ascending=False, method="min").astype(int)


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    panel = np.load(MODEL / "panel.npy", allow_pickle=True).astype(str)
    state = torch.load(MODEL / "topic_model.pt", map_location="cpu", weights_only=True)
    model = common.TopicModel(7002, num_topics=15, hidden_dim=int(state["encoder.net.0.weight"].shape[0]))
    model.load_state_dict(state)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    beta0 = pd.Series(torch.softmax(state["decoder.beta_raw"], -1).numpy()[0], index=panel)

    x, meta = discovery_fibroblasts(panel)
    with torch.no_grad():
        mu, _ = model.encoder(torch.from_numpy(x).to(device))
        t = torch.softmax(mu, -1)[:, 0].cpu().numpy()
    high = t > FROZEN_CUT
    persons = meta.patient_id.to_numpy()
    stored_inputs = pd.read_csv(RES / "mean_inputs.csv", index_col=0)
    ref1 = x[~high & meta.role.eq("discovery_foot").to_numpy()].mean(0)
    diff_reference = float(
        np.abs(ref1 - stored_inputs.baseline_low_fibroblasts.reindex(panel).to_numpy()).max()
    )
    assert diff_reference < 1e-7, diff_reference
    intact = sorted(set(meta.patient_id[meta.group.isin(["H", "DM"])]))
    assert len(intact) == 15
    ref3 = np.vstack([x[persons == p].mean(0) for p in intact]).mean(0)

    xh, ph = x[high], persons[high]
    a1, _ = integrated_gradients(
        model, xh, torch.from_numpy(ref1.astype(np.float32)).to(device)[None, :], device
    )
    a3, _ = integrated_gradients(
        model, xh, torch.from_numpy(ref3.astype(np.float32)).to(device)[None, :], device
    )
    counts = pd.Series(ph).value_counts()
    keep = sorted(counts[counts >= MIN_HIGH].index)
    v = pd.DataFrame(
        {
            "pooled_cells": a1.mean(0),
            "persons_equal": person_mean(a1, ph, keep),
            "intact_reference_persons_equal": person_mean(a3, ph, keep),
        },
        index=panel,
    )
    pooled = pd.read_csv(RES / "attribution_high_fibroblasts.csv", index_col=0).iloc[:, 0].reindex(panel)
    diff_attribution = float(np.abs(v.pooled_cells - pooled).max())
    assert diff_attribution < 1e-6, diff_attribution
    r = v.apply(ranks)
    top12 = {c: list(v[c].sort_values(ascending=False).index[:12]) for c in v}
    top20 = {c: list(v[c].sort_values(ascending=False).index[:20]) for c in v}
    variants = {}
    for c in ("persons_equal", "intact_reference_persons_equal"):
        variants[c] = {
            "spearman_with_pooled": float(spearmanr(v[c], v.pooled_cells).correlation),
            "top12_shared_with_pooled": len(set(top12[c]) & set(top12["pooled_cells"])),
            "top20_shared_with_pooled": len(set(top20[c]) & set(top20["pooled_cells"])),
            "top12": top12[c],
        }
    union = sorted(set().union(*top12.values()) | set(KEY_GENES), key=lambda g: r.loc[g, "pooled_cells"])
    table = pd.concat([v.loc[union].add_suffix("_attribution"), r.loc[union].add_suffix("_rank")], axis=1)
    table["decoder_rank"] = ranks(beta0).loc[union]
    table.to_csv(OUT / "reference_sensitivity_genes.csv")

    # Part B: published markers against genes matched on fibroblast expression and detection.
    mean_in = pd.Series(x.mean(0), index=panel)
    detect = pd.Series((x > 0).mean(0), index=panel)
    expressed = mean_in[mean_in > 0].index
    mbin = pd.qcut(mean_in[expressed].rank(method="first"), 10, labels=False)
    dbin = pd.qcut(detect[expressed].rank(method="first"), 10, labels=False)
    cell = mbin * 10 + dbin
    inpanel = [g for g in MARKERS if g in set(panel)]
    pools = {g: [h for h in cell.index[cell == cell[g]] if h not in inpanel] for g in inpanel}
    ulcer = pd.read_csv(RES / "attribution_ulcer_minus_intact.csv", index_col=0).iloc[:, 0].reindex(panel)
    rng = np.random.default_rng(20261103)
    draws = np.column_stack([rng.choice(len(pools[g]), 100_000) for g in inpanel])
    pool_arrays = [np.array(pools[g]) for g in inpanel]
    names = np.column_stack([pool_arrays[j][draws[:, j]] for j in range(len(inpanel))])
    null = {}
    for label, prof in (("high_scoring_fibroblasts", pooled), ("ulcer_minus_intact", ulcer)):
        pos = prof.clip(lower=0)
        obs = float(pos[inpanel].sum() / pos.sum())
        vals = pos.reindex(names.ravel()).to_numpy().reshape(names.shape).sum(1) / pos.sum()
        null[label] = {
            "observed_share": obs,
            "matched_median": float(np.median(vals)),
            "matched_p99": float(np.quantile(vals, 0.99)),
            "matched_sets_reaching_observed": float((vals >= obs).mean()),
        }
    res = {
        "device": device,
        "high_scoring_fibroblasts": int(high.sum()),
        "persons_with_at_least_10_high": len(keep),
        "reference_max_abs_diff": diff_reference,
        "attribution_max_abs_diff": diff_attribution,
        "pooled_top12": top12["pooled_cells"],
        "variants": variants,
        "key_gene_ranks": r.loc[[g for g in KEY_GENES if g in r.index]].to_dict(orient="index"),
        "matched_null": {
            "markers_in_panel": inpanel,
            "pool_sizes": {g: len(p) for g, p in pools.items()},
            "draws": 100_000,
            **null,
            "marker_decoder_ranks": ranks(beta0).loc[inpanel].to_dict(),
        },
    }
    (OUT / "reference_sensitivity.json").write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "high_scoring_fibroblasts",
                    "persons_with_at_least_10_high",
                    "reference_max_abs_diff",
                    "attribution_max_abs_diff",
                    "pooled_top12",
                    "variants",
                    "matched_null",
                )
            },
            indent=1,
            default=float,
        )
    )
    print(table.round(5).to_string())


if __name__ == "__main__":
    main()
