"""Projection of the acute wounds (GSE241132) through the trained model.

Part A sets the panel genes that GSE241132 lacks to zero in the discovery cells and measures the effect.
Part B projects the acute-wound cells and summarizes them by donor, time and the source study's fibroblast subtype."""

from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
import zipfile

import common
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import torch
from common import ACUTE, FOOT_TAR, MODEL, RES, TopicModel
from scipy.stats import pearsonr, spearmanr

OUT = RES
FROZEN_CUT = 0.18429584801197052


def dump(obj, name):
    def conv(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    (OUT / name).write_text(json.dumps(obj, indent=1, default=conv))


def load_model():
    panel = np.load(MODEL / "panel.npy", allow_pickle=True).astype(str)
    state = torch.load(MODEL / "topic_model.pt", map_location="cpu", weights_only=True)
    model = TopicModel(7002, num_topics=15, hidden_dim=int(state["encoder.net.0.weight"].shape[0]))
    model.load_state_dict(state)
    model.eval()
    beta = torch.softmax(state["decoder.beta_raw"], dim=-1).numpy()
    return panel, model, beta


def masked_panel(panel, missing):
    missing = set(missing)
    return np.array([f"__absent__{g}" if g in missing else g for g in panel])


def part_a(panel, model, reference, missing):
    """Discovery reproduction, then the same cells with GSE241132-absent genes zero-filled."""
    stored = common.discovery_cells()
    stored = stored.set_index("reconstructed_raw_cell_id")
    gsms = set(stored.gsm.unique())
    mpanel = masked_panel(panel, missing)
    rows, cell_rows = [], []
    with tarfile.open(FOOT_TAR, "r") as archive:
        members = [
            (re.search(r"GSM\d+", m.name).group(), m)
            for m in sorted(archive.getmembers(), key=lambda m: m.name)
            if m.isfile()
            and m.name.endswith((".csv", ".csv.gz"))
            and re.search(r"GSM\d+", m.name)
            and re.search(r"GSM\d+", m.name).group() in gsms
        ]
        assert len(members) == 25, len(members)
        for gsm, member in members:
            payload = archive.extractfile(member).read()
            counts, genes, barcodes, _ = common.read_count_member(
                payload, member.name.endswith(".gz"), 256, None
            )
            keep, *_ = common.qc_metrics(counts, genes)
            counts, barcodes = counts[keep], barcodes[keep]
            full, _ = common.project_panel(common.align_panel(counts, genes, panel)[0], model, "cpu", 512)
            mask, _ = common.project_panel(common.align_panel(counts, genes, mpanel)[0], model, "cpu", 512)
            ids = np.array([f"{gsm}:{b}" for b in barcodes])
            ref = stored.loc[ids]
            assert np.array_equal(ref.gsm.to_numpy(str), np.full(len(ids), gsm))
            diff = float(np.abs(full - ref[[f"topic_{k}" for k in range(15)]].to_numpy(float)).max())
            assert diff < 1e-5, (gsm, diff)
            fib = ref.celltype.to_numpy(str) == "fibroblast"
            cell_rows.append(
                pd.DataFrame({"gsm": gsm, "fibroblast": fib, "t0_full": full[:, 0], "t0_masked": mask[:, 0]})
            )
            rows.append(
                {
                    "gsm": gsm,
                    "title": ref.sample_title.iloc[0],
                    "arm": ref.arm.iloc[0],
                    "cells": len(ids),
                    "fibroblasts": int(fib.sum()),
                    "max_abs_reproduction_diff": diff,
                    "W_full": float((full[fib, 0] > FROZEN_CUT).mean()) if fib.any() else np.nan,
                    "W_masked": float((mask[fib, 0] > FROZEN_CUT).mean()) if fib.any() else np.nan,
                    "M_full": float(full[fib, 0].mean()) if fib.any() else np.nan,
                    "M_masked": float(mask[fib, 0].mean()) if fib.any() else np.nan,
                }
            )
            print(f"A {gsm} cells={len(ids)} fib={fib.sum()} diff={diff:.2e}", flush=True)
    spec_df = pd.DataFrame(rows)
    cells = pd.concat(cell_rows, ignore_index=True)
    fibc = cells[cells.fibroblast]
    hi_full, hi_mask = fibc.t0_full > FROZEN_CUT, fibc.t0_masked > FROZEN_CUT
    summary = {
        "specimens": len(spec_df),
        "cells": len(cells),
        "fibroblasts": int(cells.fibroblast.sum()),
        "max_abs_reproduction_diff": float(spec_df.max_abs_reproduction_diff.max()),
        "W_spearman_full_vs_masked": float(spearmanr(spec_df.W_full, spec_df.W_masked).correlation),
        "W_pearson_full_vs_masked": float(pearsonr(spec_df.W_full, spec_df.W_masked)[0]),
        "W_mean_shift_masked_minus_full": float((spec_df.W_masked - spec_df.W_full).mean()),
        "W_max_abs_shift": float((spec_df.W_masked - spec_df.W_full).abs().max()),
        "M_spearman_full_vs_masked": float(spearmanr(spec_df.M_full, spec_df.M_masked).correlation),
        "fibroblast_cell_pearson_t0": float(pearsonr(fibc.t0_full, fibc.t0_masked)[0]),
        "fibroblast_cell_above_cut_agreement": float((hi_full == hi_mask).mean()),
        "fibroblast_cells_above_cut_full": int(hi_full.sum()),
        "fibroblast_cells_above_cut_masked": int(hi_mask.sum()),
    }
    spec_df.to_csv(OUT / "gene_masking_specimens.csv", index=False)
    dump(summary, "gene_masking.json")
    return summary


def read_10x_zip(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.startswith("__MACOSX")]
        get = lambda suffix: next(n for n in names if n.endswith(suffix))
        matrix = scipy.io.mmread(io.BytesIO(gzip.decompress(z.read(get("_matrix.mtx.gz"))))).tocsr().T.tocsr()
        feats = [
            l.split("\t") for l in gzip.decompress(z.read(get("_features.tsv.gz"))).decode().splitlines()
        ]
        bars = gzip.decompress(z.read(get("_barcodes.tsv.gz"))).decode().splitlines()
    symbols = np.array([f[1] for f in feats])
    return matrix.astype(np.int32), symbols, np.array(bars)


def collapse_symbols(counts, symbols):
    """Sum columns that share a gene symbol so every symbol is unique."""
    uniq, inverse = np.unique(symbols, return_inverse=True)
    agg = sp.csr_matrix(
        (np.ones(len(symbols), dtype=np.int32), (np.arange(len(symbols)), inverse)),
        shape=(len(symbols), len(uniq)),
    )
    return (counts @ agg).tocsr().astype(np.int32), uniq


def part_b(panel, model, reference):
    meta = pd.read_csv(ACUTE / "GSE241132_cell_metadata.txt.gz", sep="\t")
    meta = meta[meta.Doublet.eq("Singlet")].copy()
    frames, coverage = [], {}
    sums, ns = {}, {}
    for z in sorted((ACUTE / "per_gsm").glob("GSM*.zip")):
        ident = re.search(r"GSM\d+_(\w+)\.zip", z.name).group(1)
        counts, symbols, bars = read_10x_zip(z)
        counts, symbols = collapse_symbols(counts, symbols)
        sub = meta[meta["orig.ident"].eq(ident)]
        bc = sub.barcode.str.replace(f"{ident}_", "", regex=False).to_numpy()
        pos = pd.Index(bars).get_indexer(bc)
        assert (pos >= 0).all(), (ident, int((pos < 0).sum()))
        counts = counts[pos]
        aligned, present = common.align_panel(counts, symbols, panel)
        theta, nonzero = common.project_panel(aligned, model, "cpu", 512)
        gate, margin, markers = common.frozen_gate(counts, symbols, reference)
        keep, detected, library, mito = common.qc_metrics(counts, symbols)
        f = pd.DataFrame(
            {
                "barcode": sub.barcode.to_numpy(),
                "sample": ident,
                "donor": sub.Patient.to_numpy(),
                "condition": sub.Condition.to_numpy(),
                "author_main": sub.newMainCellTypes.to_numpy(),
                "author_sub": sub.newCellTypes.to_numpy(),
                "frozen_gate": gate,
                "our_qc_pass": keep,
                "panel_total": np.asarray(aligned.sum(1)).ravel(),
            }
        )
        for k in range(15):
            f[f"topic_{k}"] = theta[:, k]
        frames.append(f)
        coverage[ident] = int(present)
        # Mean log1p CP10k on panel genes for each author fibroblast subtype (library from all genes).
        lib = np.asarray(counts.sum(1)).ravel().astype(np.float64)
        isfib = f.author_main.eq("Fibroblast").to_numpy()
        for kind in np.unique(f.author_sub[isfib]):
            rows = np.flatnonzero(isfib & f.author_sub.eq(kind).to_numpy())
            x = aligned[rows].astype(np.float64).multiply(1e4 / lib[rows][:, None]).tocsr()
            x.data = np.log1p(x.data)
            sums[kind] = sums.get(kind, 0) + np.asarray(x.sum(0)).ravel()
            ns[kind] = ns.get(kind, 0) + len(rows)
        print(
            f"B {ident} cells={len(f)} fib={(f.author_main == 'Fibroblast').sum()} panel_present={present}",
            flush=True,
        )
    cells = pd.concat(frames, ignore_index=True)
    cells.to_parquet(OUT / "acute_cells.parquet", index=False)
    means = pd.DataFrame({k: sums[k] / ns[k] for k in sums}, index=panel)
    means.to_csv(OUT / "acute_subtype_means.csv")
    return cells, coverage, means, ns


def summarise_b(cells, beta, panel):
    order = ["Skin", "Wound1", "Wound7", "Wound30"]
    fib = cells[cells.author_main.eq("Fibroblast")].copy()
    fib["high"] = fib.topic_0 > FROZEN_CUT
    per_sample = (
        fib.groupby(["donor", "condition"])
        .agg(
            fibroblasts=("high", "size"),
            W=("high", "mean"),
            M=("topic_0", "mean"),
            median=("topic_0", "median"),
        )
        .reset_index()
    )
    allc = cells.groupby(["donor", "condition"]).topic_0.mean().rename("S").reset_index()
    comp = (
        cells.groupby(["donor", "condition"])
        .author_main.apply(lambda s: (s == "Fibroblast").mean())
        .rename("F")
        .reset_index()
    )
    per_sample = per_sample.merge(allc).merge(comp)
    per_sample["condition"] = pd.Categorical(per_sample.condition, order, ordered=True)
    per_sample = per_sample.sort_values(["donor", "condition"])
    per_sample.to_csv(OUT / "acute_samples.csv", index=False)

    wide = per_sample.pivot(index="donor", columns="condition", values="W")
    deltas = {t: (wide[t] - wide["Skin"]).to_dict() for t in order[1:]}
    rises = {t: int((wide[t] > wide["Skin"]).sum()) for t in order[1:]}

    sub = (
        fib.groupby("author_sub")
        .agg(
            cells=("high", "size"),
            mean_t0=("topic_0", "mean"),
            median_t0=("topic_0", "median"),
            W=("high", "mean"),
        )
        .reset_index()
        .sort_values("mean_t0", ascending=False)
    )
    sub_by_donor = fib.groupby(["donor", "author_sub"]).topic_0.mean().unstack()
    fbI_top_in_each_donor = {d: str(sub_by_donor.loc[d].idxmax()) for d in sub_by_donor.index}
    sub.to_csv(OUT / "acute_subtype_loading.csv", index=False)

    # Kitagawa decomposition of the change in W between intact skin and each wound time, pooled over donors.
    decomp = {}
    for t in order[1:]:
        a, b = fib[fib.condition.eq("Skin")], fib[fib.condition.eq(t)]
        kinds = sorted(set(fib.author_sub))
        pa = a.author_sub.value_counts(normalize=True).reindex(kinds, fill_value=0)
        pb = b.author_sub.value_counts(normalize=True).reindex(kinds, fill_value=0)
        wa = a.groupby("author_sub").high.mean().reindex(kinds)
        wb = b.groupby("author_sub").high.mean().reindex(kinds)
        wa, wb = wa.fillna(wb), wb.fillna(wa)
        composition = float(((pb - pa) * (wa + wb) / 2).sum())
        within = float((((pa + pb) / 2) * (wb - wa)).sum())
        decomp[t] = {
            "W_skin": float(a.high.mean()),
            "W_wound": float(b.high.mean()),
            "delta": float(b.high.mean() - a.high.mean()),
            "composition_term": composition,
            "within_subtype_term": within,
            "FB_I_share_skin": float(pa.get("FB-I", 0)),
            "FB_I_share_wound": float(pb.get("FB-I", 0)),
        }

    # FB-I marker genes against the topic-0 decoder ranking, on author fibroblasts.
    decoder_rank = pd.Series(beta[0], index=panel).sort_values(ascending=False)
    top50 = list(decoder_rank.index[:50])
    return (
        per_sample,
        sub,
        {
            "W_by_donor": wide.to_dict(),
            "W_delta_vs_skin": deltas,
            "donors_with_rise_vs_skin": rises,
            "subtype_highest_mean_t0_in_each_donor": fbI_top_in_each_donor,
            "kitagawa": decomp,
            "decoder_top50": top50,
        },
    )


def main():
    torch.set_num_threads(16)
    torch.use_deterministic_algorithms(True)
    panel, model, beta = load_model()
    reference = common.load_marker_reference(MODEL / "marker_reference.csv")
    # Panel genes absent from GSE241132 feature symbols.
    with zipfile.ZipFile(ACUTE / "per_gsm/GSM7717079_PWH26D0.zip") as z:
        name = next(
            n for n in z.namelist() if n.endswith("_features.tsv.gz") and not n.startswith("__MACOSX")
        )
        syms = {l.split("\t")[1] for l in gzip.decompress(z.read(name)).decode().splitlines()}
    missing = [g for g in panel if g not in syms]
    t0_mass_missing = float(beta[0][np.isin(panel, missing)].sum())
    print(
        f"missing panel genes {len(missing)}; topic-0 decoder mass on them {t0_mass_missing:.4f}", flush=True
    )
    a = part_a(panel, model, reference, missing)
    a.update({"missing_panel_genes": len(missing), "topic0_decoder_mass_on_missing": t0_mass_missing})
    dump(a, "gene_masking.json")
    print(json.dumps(a, indent=1), flush=True)
    cells, coverage, means, ns = part_b(panel, model, reference)
    per_sample, sub, extra = summarise_b(cells, beta, panel)
    present = np.array([not g.startswith("__absent__") for g in panel]) & ~np.isin(panel, missing)
    others = [k for k in means.columns if k != "FB-I"]
    pooled_other = sum(means[k] * ns[k] for k in others) / sum(ns[k] for k in others)
    lfc = (means["FB-I"] - pooled_other)[present].sort_values(ascending=False)
    top30 = list(lfc.index[:30])
    dec = pd.Series(beta[0], index=panel)[present]
    extra["fbI_top30_vs_other_fibroblasts"] = top30
    extra["fbI_top30_overlap_with_decoder_top50"] = sorted(set(top30) & set(extra["decoder_top50"]))
    extra["spearman_decoder_beta0_vs_fbI_logfc_present_panel"] = float(
        spearmanr(dec, lfc.reindex(dec.index)).correlation
    )
    lfc.to_csv(OUT / "acute_subtype_fold_changes.csv", header=["delta_mean_log1p_cp10k"])
    fib = cells[cells.author_main.eq("Fibroblast")]
    lineage_agreement = {
        "author_fibroblasts": int(len(fib)),
        "frozen_gate_calls_fibroblast_among_author_fibroblasts": float(
            (fib.frozen_gate == "fibroblast").mean()
        ),
        "author_fibroblast_among_frozen_gate_fibroblasts": float(
            (cells.loc[cells.frozen_gate.eq("fibroblast"), "author_main"] == "Fibroblast").mean()
        ),
    }
    summary = {
        "partA": a,
        "panel_genes_present_per_sample": coverage,
        "lineage_agreement": lineage_agreement,
        **extra,
    }
    dump(summary, "acute_projection.json")
    print(per_sample.to_string(), flush=True)
    print(sub.to_string(), flush=True)
    print(
        json.dumps({k: v for k, v in summary.items() if k not in ("decoder_top50",)}, indent=1, default=str),
        flush=True,
    )


if __name__ == "__main__":
    main()
