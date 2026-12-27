"""Integrated gradients of the topic-0 loading by cell set, against below-cut fibroblasts and against all cells."""

from __future__ import annotations

import json
import re
import tarfile

import common
import numpy as np
import pandas as pd
import torch
from common import DATA, FOOT_TAR, MODEL, RES, TopicModel, library_normalize
from scipy.stats import spearmanr

OUT = RES
FROZEN_CUT = 0.18429584801197052
STEPS = 128


def integrated_gradients(model, x, base, device, batch=256):
    """Per-cell, per-gene attribution to theta_0 along the straight path base -> x."""
    alphas = torch.linspace(0, 1, STEPS + 1, device=device)
    w = torch.ones(STEPS + 1, device=device)
    w[0] = w[-1] = 0.5
    w = w / STEPS
    out = np.zeros(x.shape, dtype=np.float32)
    t_x = np.zeros(x.shape[0], dtype=np.float32)
    for s in range(0, x.shape[0], batch):
        xb = torch.from_numpy(x[s : s + batch]).to(device)
        grads = torch.zeros_like(xb)
        for a, wt in zip(alphas, w):
            z = (base + a * (xb - base)).requires_grad_(True)
            mu, _ = model.encoder(z)
            theta0 = torch.softmax(mu, dim=-1)[:, 0]
            (g,) = torch.autograd.grad(theta0.sum(), z)
            grads += wt * g
        out[s : s + batch] = ((xb - base) * grads).detach().cpu().numpy()
        with torch.no_grad():
            mu, _ = model.encoder(xb)
            t_x[s : s + batch] = torch.softmax(mu, -1)[:, 0].cpu().numpy()
    return out, t_x


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    panel = np.load(MODEL / "panel.npy", allow_pickle=True).astype(str)
    state = torch.load(MODEL / "topic_model.pt", map_location="cpu", weights_only=True)
    model = TopicModel(7002, num_topics=15, hidden_dim=int(state["encoder.net.0.weight"].shape[0]))
    model.load_state_dict(state)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    beta0 = torch.softmax(state["decoder.beta_raw"], -1).numpy()[0]

    proj = pd.read_parquet(DATA / "cells.parquet")
    proj = proj[proj.tissue_site.eq("foot")].set_index("reconstructed_raw_cell_id")
    wanted = set(proj.gsm.unique())
    xs, metas, base_sum, base_n = [], [], np.zeros(len(panel), np.float64), 0
    rng = np.random.default_rng(17)
    with tarfile.open(FOOT_TAR, "r") as archive:
        members = [
            (re.search(r"GSM\d+", m.name).group(), m)
            for m in sorted(archive.getmembers(), key=lambda m: m.name)
            if m.isfile()
            and m.name.endswith((".csv", ".csv.gz"))
            and re.search(r"GSM\d+", m.name)
            and re.search(r"GSM\d+", m.name).group() in wanted
        ]
        assert len(members) == 33, len(members)
        for gsm, member in members:
            counts, genes, barcodes, _ = common.read_count_member(
                archive.extractfile(member).read(), member.name.endswith(".gz"), 256, None
            )
            keep, *_ = common.qc_metrics(counts, genes)
            counts, barcodes = counts[keep], barcodes[keep]
            u = library_normalize(common.align_panel(counts, genes, panel)[0])
            ids = np.array([f"{gsm}:{b}" for b in barcodes])
            meta = proj.loc[ids]
            if meta.role.iloc[0] == "discovery_foot":
                base_sum += np.asarray(u.sum(0)).ravel()
                base_n += u.shape[0]
            lineage = meta.celltype.to_numpy(str)
            take = np.isin(lineage, ["fibroblast", "melanocyte"])
            if meta.role.iloc[0] == "discovery_foot":
                kera = np.flatnonzero(lineage == "keratinocyte")
                take[rng.choice(kera, size=min(len(kera), 80), replace=False)] = True
            idx = np.flatnonzero(take)
            xs.append(u[idx].toarray().astype(np.float32))
            m = meta.iloc[idx][["gsm", "patient_id", "group", "role", "celltype", "topic_0"]].copy()
            m["cell_id"] = ids[idx]
            metas.append(m)
            print(f"{gsm} {meta.role.iloc[0]} cells={len(ids)} selected={len(idx)}", flush=True)
    x = np.vstack(xs)
    meta = pd.concat(metas, ignore_index=True)
    base = torch.from_numpy((base_sum / base_n).astype(np.float32)).to(device)[None, :]
    attr, t_x = integrated_gradients(model, x, base, device)
    with torch.no_grad():
        mu, _ = model.encoder(base)
        t_base = float(torch.softmax(mu, -1)[0, 0])
    repro = float(np.abs(t_x - meta.topic_0.to_numpy(np.float32)).max())
    assert repro < 1e-4, repro
    completeness = np.abs(attr.sum(1) - (t_x - t_base))
    rel = completeness / np.maximum(np.abs(t_x - t_base), 1e-3)

    meta["theta0"] = t_x
    meta["high"] = meta.celltype.eq("fibroblast") & (meta.theta0 > FROZEN_CUT)
    meta["group2"] = np.where(meta.group.isin(["DFU-H", "DFU-NH"]), "ulcer", "intact")
    sets = {
        "fibroblast_high": (meta.celltype.eq("fibroblast") & meta.high).to_numpy(),
        "fibroblast_low": (meta.celltype.eq("fibroblast") & ~meta.high).to_numpy(),
        "melanocyte": meta.celltype.eq("melanocyte").to_numpy(),
        "keratinocyte": meta.celltype.eq("keratinocyte").to_numpy(),
    }
    means = pd.DataFrame({k: attr[v].mean(0) for k, v in sets.items()}, index=panel)
    means.to_csv(OUT / "attribution_by_cell_set.csv")
    dec_top50 = set(panel[np.argsort(-beta0)[:50]])
    res = {
        "device": device,
        "steps": STEPS,
        "cells": int(len(meta)),
        "baseline_theta0": t_base,
        "max_abs_reproduction_diff": repro,
        "completeness_median_abs": float(np.median(completeness)),
        "completeness_p99_rel": float(np.quantile(rel, 0.99)),
        "cell_sets": {k: int(v.sum()) for k, v in sets.items()},
    }
    tops = {}
    for k in sets:
        s = means[k]
        pos = s.clip(lower=0)
        top = list(s.sort_values(ascending=False).index[:20])
        tops[k] = top
        res[k] = {
            "mean_theta0": float(meta.theta0[sets[k]].mean()),
            "top20_attributed": top,
            "share_positive_attribution_on_decoder_top50": float(pos[sorted(dec_top50)].sum() / pos.sum()),
            "spearman_attribution_vs_beta0": float(spearmanr(s, beta0).correlation),
        }
    res["jaccard_top20_fibroblast_high_vs_melanocyte"] = len(
        set(tops["fibroblast_high"]) & set(tops["melanocyte"])
    ) / len(set(tops["fibroblast_high"]) | set(tops["melanocyte"]))

    # Second baseline for within-fibroblast questions: the mean profile of below-cut discovery fibroblasts.
    fib = meta.celltype.eq("fibroblast").to_numpy()
    low_disc = fib & ~meta.high.to_numpy() & meta.role.eq("discovery_foot").to_numpy()
    base_fib = torch.from_numpy(x[low_disc].mean(0).astype(np.float32)).to(device)[None, :]
    attr_fib, _ = integrated_gradients(model, x[fib], base_fib, device)
    with torch.no_grad():
        mu, _ = model.encoder(base_fib)
        t_base_fib = float(torch.softmax(mu, -1)[0, 0])
    comp_fib = np.abs(attr_fib.sum(1) - (t_x[fib] - t_base_fib))
    res["fibroblast_baseline"] = {
        "baseline_theta0": t_base_fib,
        "completeness_median_abs": float(np.median(comp_fib)),
    }
    hi_f = meta.high.to_numpy()[fib]
    mf = pd.Series(attr_fib[hi_f].mean(0), index=panel)
    posf = mf.clip(lower=0)
    res["fibroblast_baseline"]["high_top20"] = list(mf.sort_values(ascending=False).index[:20])
    res["fibroblast_baseline"]["high_share_positive_on_decoder_top50"] = float(
        posf[sorted(dec_top50)].sum() / posf.sum()
    )
    res["fibroblast_baseline"]["high_share_positive_top20"] = float(
        posf.sort_values(ascending=False).iloc[:20].sum() / posf.sum()
    )
    mf.to_csv(OUT / "attribution_high_fibroblasts.csv", header=["mean_attribution"])
    xin = pd.DataFrame(
        {
            "baseline_all_cells": base.cpu().numpy()[0],
            "baseline_low_fibroblasts": base_fib.cpu().numpy()[0],
            **{f"mean_input_{k}": x[v].mean(0) for k, v in sets.items()},
        },
        index=panel,
    )
    xin.to_csv(OUT / "mean_inputs.csv")

    # Ulcer versus intact fibroblasts: patient means of attribution, then the group difference.
    pat = meta[fib].patient_id.to_numpy()
    pat_ids = pd.unique(pat)
    pmean = np.vstack([attr_fib[pat == p].mean(0) for p in pat_ids])
    pgroup = pd.Series(meta[fib].groupby("patient_id").group2.first()).reindex(pat_ids).to_numpy()
    diff = pmean[pgroup == "ulcer"].mean(0) - pmean[pgroup == "intact"].mean(0)
    xmean = np.vstack([x[fib][pat == p].mean(0) for p in pat_ids])
    x_ulcer, x_intact = xmean[pgroup == "ulcer"].mean(0), xmean[pgroup == "intact"].mean(0)
    d = pd.Series(diff, index=panel).sort_values(ascending=False)
    direction = pd.DataFrame(
        {
            "attribution_difference": d,
            "mean_input_ulcer": pd.Series(x_ulcer, index=panel).reindex(d.index),
            "mean_input_intact": pd.Series(x_intact, index=panel).reindex(d.index),
        }
    )
    direction["input_ratio_ulcer_over_intact"] = (
        direction.mean_input_ulcer / direction.mean_input_intact.replace(0, np.nan)
    )
    direction.head(40).to_csv(OUT / "attribution_ulcer_minus_intact_top40.csv")
    d.to_csv(OUT / "attribution_ulcer_minus_intact.csv", header=["mean_patient_attribution_difference"])
    pos = d.clip(lower=0)
    res["ulcer_minus_intact"] = {
        "n_ulcer_patients": int((pgroup == "ulcer").sum()),
        "n_intact_donors": int((pgroup == "intact").sum()),
        "total_difference": float(d.sum()),
        "top20_genes": list(d.index[:20]),
        "share_positive_difference_top20": float(pos.iloc[:20].sum() / pos.sum()),
        "share_positive_difference_on_decoder_top50": float(pos[sorted(dec_top50)].sum() / pos.sum()),
        "top20_gained_in_ulcer": [
            g for g in d.index[:20] if direction.loc[g, "input_ratio_ulcer_over_intact"] > 1
        ],
        "top20_lost_in_ulcer": [
            g for g in d.index[:20] if direction.loc[g, "input_ratio_ulcer_over_intact"] <= 1
        ],
    }
    (OUT / "attribution_profiles.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
