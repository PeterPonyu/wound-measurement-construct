"""Attribution profiles of ulcers and of acute wounds from one shared reference and the genes measured in both."""

from __future__ import annotations

import gzip
import json
import re
import tarfile
import zipfile

import common
import numpy as np
import pandas as pd
import torch
from common import ACUTE, DATA, FOOT_TAR, MODEL, RES, library_normalize
from scipy.stats import spearmanr

OUT = RES
FROZEN_CUT = 0.18429584801197052
STEPS = 128


import acute_projection


def integrated_gradients(model, x, base, device, batch=256):
    """Per-cell, per-gene attribution to theta_0 along the straight path base -> x (128 trapezoid steps)."""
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
            (g,) = torch.autograd.grad(torch.softmax(mu, dim=-1)[:, 0].sum(), z)
            grads += wt * g
        out[s : s + batch] = ((xb - base) * grads).detach().cpu().numpy()
        with torch.no_grad():
            mu, _ = model.encoder(xb)
            t_x[s : s + batch] = torch.softmax(mu, -1)[:, 0].cpu().numpy()
    return out, t_x


def discovery_fibroblasts(panel, mpanel):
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
        assert len(members) == 33, len(members)
        for gsm, member in members:
            counts, genes, barcodes, _ = common.read_count_member(
                archive.extractfile(member).read(), member.name.endswith(".gz"), 256, None
            )
            keep, *_ = common.qc_metrics(counts, genes)
            counts, barcodes = counts[keep], barcodes[keep]
            ids = np.array([f"{gsm}:{b}" for b in barcodes])
            meta = proj.loc[ids]
            fib = np.flatnonzero(meta.celltype.to_numpy(str) == "fibroblast")
            u = library_normalize(common.align_panel(counts[fib], genes, mpanel)[0])
            xs.append(u.toarray().astype(np.float32))
            metas.append(meta.iloc[fib][["gsm", "patient_id", "group", "role"]].reset_index(drop=True))
            print(f"discovery {gsm} fibroblasts={len(fib)}", flush=True)
    return np.vstack(xs), pd.concat(metas, ignore_index=True)


def acute_fibroblasts(panel):
    meta = pd.read_csv(ACUTE / "GSE241132_cell_metadata.txt.gz", sep="\t")
    meta = meta[meta.Doublet.eq("Singlet") & meta.newMainCellTypes.eq("Fibroblast")]
    xs, metas = [], []
    for z in sorted((ACUTE / "per_gsm").glob("GSM*.zip")):
        ident = re.search(r"GSM\d+_(\w+)\.zip", z.name).group(1)
        counts, symbols, bars = acute_projection.read_10x_zip(z)
        counts, symbols = acute_projection.collapse_symbols(counts, symbols)
        sub = meta[meta["orig.ident"].eq(ident)]
        pos = pd.Index(bars).get_indexer(sub.barcode.str.replace(f"{ident}_", "", regex=False).to_numpy())
        assert (pos >= 0).all()
        u = library_normalize(common.align_panel(counts[pos], symbols, panel)[0])
        xs.append(u.toarray().astype(np.float32))
        metas.append(
            pd.DataFrame(
                {
                    "barcode": sub.barcode.to_numpy(),
                    "donor": sub.Patient.to_numpy(),
                    "condition": sub.Condition.to_numpy(),
                    "author_sub": sub.newCellTypes.to_numpy(),
                }
            )
        )
        print(f"acute {ident} fibroblasts={len(sub)}", flush=True)
    return np.vstack(xs), pd.concat(metas, ignore_index=True)


def top(s, n=20):
    return list(s.sort_values(ascending=False).index[:n])


def main():
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    panel = np.load(MODEL / "panel.npy", allow_pickle=True).astype(str)
    state = torch.load(MODEL / "topic_model.pt", map_location="cpu", weights_only=True)
    model = acute_projection.TopicModel(
        7002, num_topics=15, hidden_dim=int(state["encoder.net.0.weight"].shape[0])
    )
    model.load_state_dict(state)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    with zipfile.ZipFile(ACUTE / "per_gsm/GSM7717079_PWH26D0.zip") as z:
        name = next(
            n for n in z.namelist() if n.endswith("_features.tsv.gz") and not n.startswith("__MACOSX")
        )
        syms = {l.split("\t")[1] for l in gzip.decompress(z.read(name)).decode().splitlines()}
    missing = [g for g in panel if g not in syms]
    measured = ~np.isin(panel, missing)
    mpanel = acute_projection.masked_panel(panel, missing)

    xd, md = discovery_fibroblasts(panel, mpanel)
    xa, ma = acute_fibroblasts(panel)
    assert float(np.abs(xd[:, ~measured]).max()) == 0 and float(np.abs(xa[:, ~measured]).max()) == 0

    with torch.no_grad():
        mu, _ = model.encoder(torch.from_numpy(xd).to(device))
        td = torch.softmax(mu, -1)[:, 0].cpu().numpy()
    low = (td <= FROZEN_CUT) & md.role.eq("discovery_foot").to_numpy()
    base = torch.from_numpy(xd[low].mean(0).astype(np.float32)).to(device)[None, :]
    with torch.no_grad():
        mu, _ = model.encoder(base)
        t_base = float(torch.softmax(mu, -1)[0, 0])

    ad, td2 = integrated_gradients(model, xd, base, device)
    aa, ta = integrated_gradients(model, xa, base, device)
    stored = (
        pd.read_parquet(RES / "acute_cells.parquet", columns=["barcode", "topic_0"])
        .set_index("barcode")
        .topic_0
    )
    diff_acute = float(np.abs(ta - stored.loc[ma.barcode].to_numpy(np.float32)).max())
    assert diff_acute < 1e-4, diff_acute
    comp_d = np.abs(ad.sum(1) - (td2 - t_base))
    comp_a = np.abs(aa.sum(1) - (ta - t_base))

    # Discovery: person means, ulcer minus intact.
    md["group2"] = np.where(md.group.isin(["DFU-H", "DFU-NH"]), "ulcer", "intact")
    persons = md.patient_id.to_numpy()
    pids = pd.unique(persons)
    pmean = np.vstack([ad[persons == p].mean(0) for p in pids])
    pinput = np.vstack([xd[persons == p].mean(0) for p in pids])
    pgroup = md.groupby("patient_id").group2.first().reindex(pids).to_numpy()
    assert (pgroup == "ulcer").sum() == 11 and (pgroup == "intact").sum() == 15
    diffs = {"ulcer_minus_intact": pmean[pgroup == "ulcer"].mean(0) - pmean[pgroup == "intact"].mean(0)}
    ratios = {
        "ulcer_minus_intact": pinput[pgroup == "ulcer"].mean(0)
        / np.where(pinput[pgroup == "intact"].mean(0) > 0, pinput[pgroup == "intact"].mean(0), np.nan)
    }
    loading_change = {
        "ulcer_minus_intact": float(
            np.mean([td2[persons == p].mean() for p in pids[pgroup == "ulcer"]])
            - np.mean([td2[persons == p].mean() for p in pids[pgroup == "intact"]])
        )
    }

    # Acute wounds: per donor, mean day-1 (and day-7) minus mean intact fibroblast attribution.
    for donor in sorted(ma.donor.unique()):
        skin = (ma.donor.eq(donor) & ma.condition.eq("Skin")).to_numpy()
        for cond, tag in (("Wound1", "day1"), ("Wound7", "day7")):
            wnd = (ma.donor.eq(donor) & ma.condition.eq(cond)).to_numpy()
            key = f"{donor}_{tag}_minus_intact"
            diffs[key] = aa[wnd].mean(0) - aa[skin].mean(0)
            base_in = xa[skin].mean(0)
            ratios[key] = xa[wnd].mean(0) / np.where(base_in > 0, base_in, np.nan)
            loading_change[key] = float(ta[wnd].mean() - ta[skin].mean())
    D = pd.DataFrame(diffs, index=panel)[measured]
    R = pd.DataFrame(ratios, index=panel)[measured]
    day1 = [c for c in D.columns if c.endswith("day1_minus_intact")]
    D["acute_day1_mean_of_donors"] = D[day1].mean(1)
    D.to_csv(OUT / "acute_attribution_differences.csv")
    R.to_csv(OUT / "acute_attribution_input_ratios.csv")

    U = D.ulcer_minus_intact
    utop = top(U)
    cmp_rows = []
    for c in D.columns:
        if c == "ulcer_minus_intact":
            continue
        s = D[c]
        ctop = top(s)
        pos = s.clip(lower=0)
        cmp_rows.append(
            {
                "contrast": c,
                "loading_change": loading_change.get(c, float(np.mean([loading_change[k] for k in day1]))),
                "attribution_sum": float(s.sum()),
                "spearman_with_ulcer_all_measured_genes": float(spearmanr(s, U).correlation),
                "spearman_with_ulcer_union_top50": float(
                    spearmanr(
                        s[sorted(set(top(s, 50)) | set(top(U, 50)))],
                        U[sorted(set(top(s, 50)) | set(top(U, 50)))],
                    ).correlation
                ),
                "top20_overlap_with_ulcer_top20": len(set(ctop) & set(utop)),
                "ulcer_top20_with_same_sign": int((s[utop] > 0).sum()),
                "share_positive_on_ulcer_top20": float(pos[utop].sum() / pos.sum()),
                "share_positive_on_own_top20": float(pos[ctop].sum() / pos.sum()),
                "top10": ", ".join(ctop[:10]),
            }
        )
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(OUT / "acute_attribution_comparison.csv", index=False)
    donors_d1 = [D[c] for c in day1]
    between = [
        float(spearmanr(a, b).correlation) for i, a in enumerate(donors_d1) for b in donors_d1[i + 1 :]
    ]
    lead = sorted(set(utop) | set(top(D.acute_day1_mean_of_donors)))
    table = pd.DataFrame(
        {
            "ulcer_minus_intact": U[lead],
            "ulcer_rank": U.rank(ascending=False)[lead].astype(int),
            "ulcer_input_ratio": R.ulcer_minus_intact[lead],
            "acute_day1_mean": D.acute_day1_mean_of_donors[lead],
            "acute_day1_rank": D.acute_day1_mean_of_donors.rank(ascending=False)[lead].astype(int),
            **{f"{c.split('_')[0]}_day1": D[c][lead] for c in day1},
            **{f"{c.split('_')[0]}_day1_input_ratio": R[c][lead] for c in day1},
        }
    ).sort_values("ulcer_rank")
    table.to_csv(OUT / "acute_attribution_leading_genes.csv")
    published = (
        pd.read_csv(RES / "attribution_ulcer_minus_intact.csv", index_col=0).iloc[:, 0].reindex(D.index)
    )
    res = {
        "device": device,
        "steps": STEPS,
        "measured_panel_genes": int(measured.sum()),
        "unmeasured_panel_genes": len(missing),
        "discovery_fibroblasts": int(len(md)),
        "acute_fibroblasts": int(len(ma)),
        "reference_cells": int(low.sum()),
        "reference_theta0": t_base,
        "acute_max_abs_diff": diff_acute,
        "completeness_median_abs": {"discovery": float(np.median(comp_d)), "acute": float(np.median(comp_a))},
        "spearman_masked_vs_published_ulcer_contrast": float(spearmanr(U, published).correlation),
        "between_donor_day1_spearman": between,
        "ulcer_top20": utop,
        "acute_day1_mean_top20": top(D.acute_day1_mean_of_donors),
        "comparison": cmp.to_dict(orient="records"),
        "ulcer_top20_same_sign_in_at_least_2_of_3_donors": int(
            sum((D.loc[g, day1] > 0).sum() >= 2 for g in utop)
        ),
        "chi3l1": {
            "ulcer_rank": int(U.rank(ascending=False)["CHI3L1"]),
            "acute_day1_ranks": [int(D[c].rank(ascending=False)["CHI3L1"]) for c in day1],
        },
    }
    (OUT / "acute_attribution.json").write_text(json.dumps(res, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(cmp.drop(columns=["top10"]).round(3).to_string())
    print(cmp[["contrast", "top10"]].to_string())
    print(json.dumps({k: v for k, v in res.items() if k not in ("comparison",)}, indent=1, default=float))
    print(table.round(5).head(30).to_string())


if __name__ == "__main__":
    main()
