"""Published markers of the healing-associated fibroblasts, scored from raw counts.

Module score: mean log1p CP10k of MMP1, MMP3, MMP11, HIF1A, CHI3L1 and TNFAIP6. Positive cell: at least two of
MMP1, MMP3, CHI3L1 and TNFAIP6 detected. Part A: attribution and decoder ranks. Part B: people of GSE165816.
Part C: acute wounds."""

from __future__ import annotations

import json
import re
import tarfile

import common
import numpy as np
import pandas as pd
import torch
from common import ACUTE, DATA, FOOT_TAR, MODEL, RES
from scipy.stats import rankdata, spearmanr, ttest_ind

OUT = RES
FROZEN_CUT = 0.18429584801197052
MARKERS = ["MMP1", "MMP3", "MMP11", "HIF1A", "CHI3L1", "TNFAIP6"]
CORE = ["MMP1", "MMP3", "CHI3L1", "TNFAIP6"]
MIN_CORE = 2


import acute_projection
import ulcer_thresholds


def dump(obj, name):
    def conv(o):
        if isinstance(o, (np.integer, np.bool_)):
            return o.item()
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))

    (OUT / name).write_text(json.dumps(obj, indent=1, default=conv))


ABSENT: dict[str, list[str]] = {}


def marker_block(counts, genes, sample):
    """Library size over all genes and raw counts of the six markers, in MARKERS order.

    GSE165816 sample matrices list only genes detected in that sample, so a marker missing from a sample has zero
    counts in all of its cells and is zero-filled, as the shared panel alignment does."""
    genes = np.asarray(genes)
    lib = np.asarray(counts.sum(1)).ravel().astype(np.float64)
    raw = np.zeros((counts.shape[0], len(MARKERS)))
    for j, g in enumerate(MARKERS):
        hits = np.flatnonzero(genes == g)
        assert len(hits) <= 1, (sample, g, len(hits))
        if len(hits):
            raw[:, j] = counts[:, int(hits[0])].toarray().ravel()
        else:
            ABSENT.setdefault(sample, []).append(g)
    return lib, raw


def score(frame, lib, raw):
    x = np.log1p(raw * (1e4 / lib)[:, None])
    for j, g in enumerate(MARKERS):
        frame[f"n_{g}"] = raw[:, j].astype(np.int32)
    frame["module"] = x.mean(1)
    frame["core"] = (raw[:, [MARKERS.index(g) for g in CORE]] > 0).sum(1)
    return frame


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def part_a():
    panel = np.load(MODEL / "panel.npy", allow_pickle=True).astype(str)
    state = torch.load(MODEL / "topic_model.pt", map_location="cpu", weights_only=True)
    dec = pd.Series(torch.softmax(state["decoder.beta_raw"], dim=-1).numpy()[0], index=panel)
    res = RES
    hi = pd.read_csv(res / "attribution_high_fibroblasts.csv", index_col=0).iloc[:, 0]
    dif = pd.read_csv(res / "attribution_ulcer_minus_intact.csv", index_col=0).iloc[:, 0]
    xin = pd.read_csv(res / "mean_inputs.csv", index_col=0)
    assert set(hi.index) == set(panel) == set(dif.index) and len(hi) == len(dif) == len(panel)
    hi, dif = hi.reindex(panel), dif.reindex(panel)
    rank = lambda s: s.rank(ascending=False, method="min").astype(int)
    rd, rh, rf = rank(dec), rank(hi), rank(dif)
    rows = []
    for g in MARKERS:
        if g not in dec.index:
            rows.append({"gene": g, "in_panel": False})
            continue
        base = xin.at[g, "baseline_low_fibroblasts"]
        rows.append(
            {
                "gene": g,
                "in_panel": True,
                "decoder_weight": dec[g],
                "decoder_rank": rd[g],
                "attribution_high_fibroblasts": hi[g],
                "attribution_rank": rh[g],
                "input_ratio_high_over_below_cut": xin.at[g, "mean_input_fibroblast_high"] / base
                if base > 0
                else np.nan,
                "ulcer_minus_intact_attribution": dif[g],
                "ulcer_minus_intact_rank": rf[g],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "published_marker_attribution.csv", index=False)
    inpanel = [g for g in MARKERS if g in dec.index]
    pos_hi, pos_dif = hi.clip(lower=0), dif.clip(lower=0)
    rng = np.random.default_rng(20261103)
    draws = np.stack([rng.choice(len(panel), len(inpanel), replace=False) for _ in range(100_000)])
    share = lambda s, genes: float(s[genes].sum() / s.sum())
    null_hi = pos_hi.to_numpy()[draws].sum(1) / pos_hi.sum()
    null_dif = pos_dif.to_numpy()[draws].sum(1) / pos_dif.sum()
    core_in = [g for g in CORE if g in dec.index]
    return table, {
        "genes_in_panel": inpanel,
        "core_genes_in_top50_attribution": int(sum(rh[g] <= 50 for g in core_in)),
        "core_genes_in_top50_decoder": int(sum(rd[g] <= 50 for g in core_in)),
        "share_positive_attribution_high_fibroblasts": share(pos_hi, inpanel),
        "share_positive_ulcer_minus_intact": share(pos_dif, inpanel),
        "random_gene_sets_reaching_share_high": float((null_hi >= share(pos_hi, inpanel)).mean()),
        "random_gene_sets_reaching_share_ulcer_minus_intact": float(
            (null_dif >= share(pos_dif, inpanel)).mean()
        ),
        "random_gene_set_draws": len(draws),
    }


def part_b():
    cols = ["gsm", "raw_row_0", "celltype", "topic_0", "patient_id", "group", "tissue_site"]
    cells = pd.read_parquet(DATA / "cells.parquet", columns=cols)
    foot = cells[cells.tissue_site.eq("foot")]
    gsms = set(foot.gsm)
    frames = []
    with tarfile.open(FOOT_TAR, "r") as archive:
        members = [
            (re.search(r"GSM\d+", m.name).group(), m)
            for m in sorted(archive.getmembers(), key=lambda m: m.name)
            if m.isfile() and re.search(r"GSM\d+", m.name) and re.search(r"GSM\d+", m.name).group() in gsms
        ]
        assert len(members) == len(gsms) == 33, (len(members), len(gsms))
        for gsm, member in members:
            counts, genes, barcodes, _ = common.read_count_member(
                archive.extractfile(member).read(), member.name.endswith(".gz"), 256, None
            )
            sub = foot[foot.gsm.eq(gsm)].copy()
            pos = sub.raw_row_0.to_numpy()
            assert (pos >= 0).all(), (gsm, int((pos < 0).sum()))
            lib, raw = marker_block(counts[pos], genes, gsm)
            sub["library"] = lib
            frames.append(score(sub, lib, raw))
            print(f"B {gsm} cells={len(sub)} fib={(sub.celltype == 'fibroblast').sum()}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.drop(columns=["tissue_site"]).to_parquet(OUT / "published_marker_foot_cells.parquet", index=False)
    return df


def readouts(b):
    fib = b[b.celltype.eq("fibroblast")]
    high, positive = fib.topic_0 > FROZEN_CUT, fib.core >= MIN_CORE
    return {
        "n_cells": len(b),
        "n_fib": len(fib),
        "F": len(fib) / len(b),
        "M": fib.topic_0.mean(),
        "W": high.mean(),
        "WF": high.sum() / len(b),
        "R1": fib.module.mean(),
        "R2": positive.mean(),
        "R3": positive.sum() / len(b),
        "R2_min1": (fib.core >= 1).mean(),
        "R2_min3": (fib.core >= 3).mean(),
        **{f"detected_{g}": (fib[f"n_{g}"] > 0).mean() for g in MARKERS},
    }


def contrast(x, y, mean_test=True):
    x, y = np.asarray(x, float), np.asarray(y, float)
    p_mw, a = ulcer_thresholds.exact_mw(x, y)
    out = {
        "mean_first": x.mean(),
        "mean_second": y.mean(),
        "difference": x.mean() - y.mean(),
        "ratio": x.mean() / y.mean() if y.mean() > 0 else np.nan,
        "p_exact_mw": p_mw,
        "auc": a,
        "p_welch": float(ttest_ind(x, y, equal_var=False).pvalue),
    }
    if mean_test:
        out["p_exact_mean_difference"] = ulcer_thresholds.exact_mean_diff(x, y)
    return out


def summarise_b(df):
    persons = pd.DataFrame(
        [
            {"patient_id": pid, "group": g, **readouts(b)}
            for (pid, g), b in df.groupby(["patient_id", "group"])
        ]
    )
    persons.to_csv(OUT / "published_marker_people.csv", index=False)
    stored = pd.read_csv(RES / "people_readouts.csv").set_index("patient_id")
    difference = {
        k: float(
            np.abs(persons.set_index("patient_id")[k] - stored.loc[persons.patient_id, c].to_numpy()).max()
        )
        for k, c in (("M", "M"), ("W", f"W_{FROZEN_CUT:.4f}"), ("F", "F"))
    }
    # topic_0 is stored as float32, so the fibroblast mean M agrees to float32 summation precision only.
    assert difference["M"] < 1e-6 and difference["W"] < 1e-12 and difference["F"] < 1e-12, difference
    ulcer_specimens = df[df.group.isin(["DFU-H", "DFU-NH"])]
    specimens = pd.DataFrame(
        [
            {"gsm": s, "patient_id": b.patient_id.iloc[0], "group": b.group.iloc[0], **readouts(b)}
            for s, b in ulcer_specimens.groupby("gsm")
        ]
    )
    specimens.to_csv(OUT / "published_marker_ulcer_specimens.csv", index=False)
    assert (specimens.group == "DFU-H").sum() == 9 and (specimens.group == "DFU-NH").sum() == 5

    keys = ["R1", "R2", "R3", "M", "W", "WF", "R2_min1", "R2_min3"]
    h, n = persons[persons.group.eq("DFU-H")], persons[persons.group.eq("DFU-NH")]
    sh, sn = specimens[specimens.group.eq("DFU-H")], specimens[specimens.group.eq("DFU-NH")]
    ulcer, intact = persons[persons.group.isin(["DFU-H", "DFU-NH"])], persons[persons.group.isin(["H", "DM"])]
    dm = persons[persons.group.eq("DM")]
    assert (len(h), len(n), len(ulcer), len(intact), len(dm)) == (7, 4, 11, 15, 6)
    healing_patients = {k: contrast(h[k], n[k]) for k in keys}
    healing_specimens = {k: contrast(sh[k], sn[k]) for k in keys}
    ulcer_intact = {k: contrast(ulcer[k], intact[k], mean_test=False) for k in keys}
    ulcer_dm = {k: contrast(ulcer[k], dm[k], mean_test=False) for k in keys}
    both = pd.concat([ulcer, intact])
    person_corr = {
        f"{a}_vs_{b}": {
            "all_26": float(spearmanr(both[a], both[b]).correlation),
            "ulcer_11": float(spearmanr(ulcer[a], ulcer[b]).correlation),
        }
        for a, b in (("R1", "M"), ("R2", "W"), ("R3", "WF"))
    }
    fib = df[df.celltype.eq("fibroblast")]
    high, positive = fib.topic_0 > FROZEN_CUT, fib.core >= MIN_CORE
    cell_level = {
        "foot_fibroblasts": len(fib),
        "spearman_module_vs_topic0": float(spearmanr(fib.module, fib.topic_0).correlation),
        "auc_module_above_vs_below_cut": auc(fib.module[high].to_numpy(), fib.module[~high].to_numpy()),
        "module_positive_fraction_above_cut": float(positive[high].mean()),
        "module_positive_fraction_below_cut": float(positive[~high].mean()),
        "above_cut_fraction_among_module_positive": float(high[positive].mean()),
        "above_cut_fraction_among_module_negative": float(high[~positive].mean()),
    }
    names = {
        "healing_patients": "healed vs non-healed patients (7 vs 4)",
        "healing_specimens": "healed vs non-healed specimens (9 vs 5)",
        "ulcer_vs_intact": "ulcer patients vs intact-foot donors (11 vs 15)",
        "ulcer_vs_diabetic_intact": "ulcer patients vs diabetic intact-foot donors (11 vs 6)",
    }
    blocks = {
        "healing_patients": healing_patients,
        "healing_specimens": healing_specimens,
        "ulcer_vs_intact": ulcer_intact,
        "ulcer_vs_diabetic_intact": ulcer_dm,
    }
    pd.DataFrame(
        [{"contrast": names[c], "readout": k, **v} for c, block in blocks.items() for k, v in block.items()]
    ).to_csv(OUT / "published_marker_contrasts.csv", index=False)
    return (
        persons,
        specimens,
        {
            "max_difference_from_people_readouts": difference,
            "healing_patients": healing_patients,
            "healing_specimens": healing_specimens,
            "ulcer_vs_intact": ulcer_intact,
            "ulcer_vs_diabetic_intact": ulcer_dm,
            "person_spearman": person_corr,
            "cell_level": cell_level,
        },
    )


def part_c():
    meta = pd.read_csv(ACUTE / "GSE241132_cell_metadata.txt.gz", sep="\t")
    meta = meta[meta.Doublet.eq("Singlet")]
    frames = []
    for z in sorted((ACUTE / "per_gsm").glob("GSM*.zip")):
        ident = re.search(r"GSM\d+_(\w+)\.zip", z.name).group(1)
        counts, symbols, bars = acute_projection.read_10x_zip(z)
        counts, symbols = acute_projection.collapse_symbols(counts, symbols)
        sub = meta[meta["orig.ident"].eq(ident)]
        pos = pd.Index(bars).get_indexer(sub.barcode.str.replace(f"{ident}_", "", regex=False).to_numpy())
        assert (pos >= 0).all(), (ident, int((pos < 0).sum()))
        lib, raw = marker_block(counts[pos], symbols, ident)
        f = pd.DataFrame(
            {
                "barcode": sub.barcode.to_numpy(),
                "donor": sub.Patient.to_numpy(),
                "condition": sub.Condition.to_numpy(),
                "author_main": sub.newMainCellTypes.to_numpy(),
                "author_sub": sub.newCellTypes.to_numpy(),
                "library": lib,
            }
        )
        frames.append(score(f, lib, raw))
        print(f"C {ident} cells={len(f)} fib={(f.author_main == 'Fibroblast').sum()}", flush=True)
    cells = pd.concat(frames, ignore_index=True)
    topic = pd.read_parquet(RES / "acute_cells.parquet", columns=["barcode", "topic_0"])
    cells = cells.merge(topic, on="barcode", how="left", validate="one_to_one")
    assert cells.topic_0.notna().all()
    cells.to_parquet(OUT / "published_marker_acute_cells.parquet", index=False)
    order = ["Skin", "Wound1", "Wound7", "Wound30"]
    rows = []
    for (donor, cond), b in cells.groupby(["donor", "condition"]):
        fib = b[b.author_main.eq("Fibroblast")]
        positive = fib.core >= MIN_CORE
        rows.append(
            {
                "donor": donor,
                "condition": cond,
                "cells": len(b),
                "fibroblasts": len(fib),
                "R1": fib.module.mean(),
                "R2": positive.mean(),
                "R3": positive.sum() / len(b),
                "W": (fib.topic_0 > FROZEN_CUT).mean(),
                **{f"detected_{g}": (fib[f"n_{g}"] > 0).mean() for g in MARKERS},
            }
        )
    samples = pd.DataFrame(rows)
    samples["condition"] = pd.Categorical(samples.condition, order, ordered=True)
    samples = samples.sort_values(["donor", "condition"])
    samples.to_csv(OUT / "published_marker_acute_samples.csv", index=False)
    fib = cells[cells.author_main.eq("Fibroblast")]
    by_sub = (
        fib.assign(positive=fib.core >= MIN_CORE)
        .groupby(["author_sub", "condition"])
        .positive.mean()
        .unstack()
        .reindex(columns=order)
    )
    by_sub.to_csv(OUT / "published_marker_acute_subtypes.csv")
    wide = {k: samples.pivot(index="donor", columns="condition", values=k) for k in ("R1", "R2", "R3")}
    stored_w = pd.read_csv(RES / "acute_samples.csv")
    check = samples.merge(
        stored_w[["donor", "condition", "W"]].astype({"condition": str}),
        on=["donor", "condition"],
        suffixes=("", "_e2"),
    )
    assert len(check) == 12 and float((check.W - check.W_e2).abs().max()) < 1e-12
    return samples, {
        "author_fibroblasts": len(fib),
        "spearman_module_vs_topic0_author_fibroblasts": float(spearmanr(fib.module, fib.topic_0).correlation),
        "donors_with_rise_day1_vs_skin": {k: int((w["Wound1"] > w["Skin"]).sum()) for k, w in wide.items()},
        "donors_with_fall_day30_vs_day1": {
            k: int((w["Wound30"] < w["Wound1"]).sum()) for k, w in wide.items()
        },
        "donors_with_day30_below_skin": {k: int((w["Wound30"] < w["Skin"]).sum()) for k, w in wide.items()},
        "spearman_R2_vs_W_12_samples": float(spearmanr(samples.R2, samples.W).correlation),
        "subtype_positive_fraction": by_sub.to_dict(),
    }


def main():
    attribution, sa = part_a()
    print(attribution.to_string(), json.dumps(sa, indent=1), sep="\n", flush=True)
    df = part_b()
    persons, specimens, sb = summarise_b(df)
    sb["markers_absent_from_sample_matrix"] = dict(ABSENT)
    samples, sc = part_c()
    hp, ui = sb["healing_patients"], sb["ulcer_vs_intact"]
    summary = {
        "markers": MARKERS,
        "core": CORE,
        "min_core_detected": MIN_CORE,
        "part_a": sa,
        "part_b": sb,
        "part_c": sc,
    }
    dump(summary, "published_markers.json")
    print(persons.to_string(), specimens.to_string(), samples.to_string(), sep="\n", flush=True)
    print(
        json.dumps({k: v for k, v in summary.items() if k not in ("part_c",)}, indent=1, default=float),
        flush=True,
    )
    print(json.dumps(sc, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
