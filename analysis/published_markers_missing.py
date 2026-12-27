"""Published markers: do the results depend on setting genes missing from a released matrix to zero?"""

from __future__ import annotations

import json
import re
import tarfile

import common
import numpy as np
import pandas as pd
from common import FOOT_TAR, RES

OUT = RES


import published_markers

MARKERS, CORE, CUT = published_markers.MARKERS, published_markers.CORE, published_markers.FROZEN_CUT


def release_structure(gsms):
    rows = []
    with tarfile.open(FOOT_TAR, "r") as archive:
        for member in sorted(archive.getmembers(), key=lambda m: m.name):
            hit = re.search(r"GSM\d+", member.name)
            if not member.isfile() or not hit or hit.group() not in gsms:
                continue
            counts, genes, barcodes, _ = common.read_count_member(
                archive.extractfile(member).read(), member.name.endswith(".gz"), 256, None
            )
            _, detected, _, mito = common.qc_metrics(counts, genes)
            positive = np.asarray((counts > 0).sum(0)).ravel()
            rows.append(
                {
                    "gsm": hit.group(),
                    "barcodes": counts.shape[0],
                    "listed_genes": len(genes),
                    "min_detected_genes_per_barcode": int(detected.min()),
                    "max_mitochondrial_fraction": float(mito.max()),
                    "listed_genes_0_positive": int((positive == 0).sum()),
                    "listed_genes_1_positive": int((positive == 1).sum()),
                    "listed_genes_2_positive": int((positive == 2).sum()),
                    "markers_absent": ";".join(g for g in MARKERS if g not in set(genes)),
                }
            )
            print(
                f"0 {hit.group()} genes={len(genes)} min_detected={detected.min()} max_mito={mito.max():.3f}",
                flush=True,
            )
    return pd.DataFrame(rows)


def readouts(b, module_col, core_col, min_core):
    fib = b[b.celltype.eq("fibroblast")]
    positive = fib[core_col] >= min_core
    return {"R1": fib[module_col].mean(), "R2": positive.mean(), "R3": positive.sum() / len(b)}


def persons(cells, module_col="module", core_col="core", min_core=2):
    return pd.DataFrame(
        [
            {"patient_id": p, "group": g, **readouts(b, module_col, core_col, min_core)}
            for (p, g), b in cells.groupby(["patient_id", "group"])
        ]
    )


def contrasts(table, tag, healing_only=False):
    h, n = table[table.group.eq("DFU-H")], table[table.group.eq("DFU-NH")]
    ulcer, intact = table[table.group.isin(["DFU-H", "DFU-NH"])], table[table.group.isin(["H", "DM"])]
    rows = []
    for k in ("R1", "R2", "R3"):
        rows.append(
            {
                "analysis": tag,
                "contrast": f"healed vs non-healed ({len(h)} vs {len(n)})",
                "readout": k,
                **published_markers.contrast(h[k], n[k]),
            }
        )
        if not healing_only:
            rows.append(
                {
                    "analysis": tag,
                    "contrast": f"ulcer vs intact ({len(ulcer)} vs {len(intact)})",
                    "readout": k,
                    **published_markers.contrast(ulcer[k], intact[k], mean_test=False),
                }
            )
    return rows


def main():
    cells = pd.read_parquet(OUT / "published_marker_foot_cells.parquet")
    summary = json.loads((OUT / "published_markers.json").read_text())
    absent = summary["part_b"]["markers_absent_from_sample_matrix"]
    lib = cells.library.to_numpy()
    for g in MARKERS:
        cells[f"x_{g}"] = np.log1p(cells[f"n_{g}"].to_numpy() * 1e4 / lib)

    structure = release_structure(set(cells.gsm))
    structure.to_csv(OUT / "released_matrices.csv", index=False)
    assert {r.gsm: r.markers_absent for r in structure.itertuples() if r.markers_absent} == {
        k: ";".join(v) for k, v in absent.items()
    }

    base = persons(cells)
    stored = pd.read_csv(OUT / "published_marker_people.csv").set_index("patient_id")
    assert np.allclose(
        base.set_index("patient_id")[["R1", "R2", "R3"]],
        stored.loc[base.patient_id, ["R1", "R2", "R3"]],
        rtol=0,
        atol=1e-12,
    )
    rows = contrasts(base, "primary")

    affected = sorted(set(cells.loc[cells.gsm.isin(absent), "patient_id"]))
    affected_ulcer = sorted(
        set(base.loc[base.patient_id.isin(affected) & base.group.isin(["DFU-H", "DFU-NH"]), "patient_id"])
    )
    rows += contrasts(
        base[~base.patient_id.isin(affected_ulcer)], "without affected ulcer patient", healing_only=True
    )

    common = [g for g in MARKERS if not any(g in v for v in absent.values())]
    common_core = [g for g in CORE if g in common]
    cells["module_common"] = cells[[f"x_{g}" for g in common]].mean(1)
    cells["core_common"] = (cells[[f"n_{g}" for g in common_core]] > 0).sum(1)
    rows += contrasts(persons(cells, "module_common", "core_common", len(common_core)), "common-gene module")

    # Adversarial bound: 2 positive fibroblasts per absent marker and specimen, largest observed count, placed where
    # they raise readouts most (cells one core marker short of positive, then the smallest libraries).
    fib_all = cells[cells.celltype.eq("fibroblast")]
    bounded = cells.copy()
    added = []
    for gsm, genes in absent.items():
        for g in genes:
            cmax = int(fib_all[f"n_{g}"].max())
            pool = bounded[(bounded.gsm == gsm) & bounded.celltype.eq("fibroblast")]
            need = 2 - 1 if g in CORE else 99
            order = pool.assign(key=(pool.core == need).astype(int)).sort_values(
                ["key", "library"], ascending=[False, True]
            )
            for idx in order.index[:2]:
                bounded.loc[idx, f"n_{g}"] = cmax
                added.append({"gsm": gsm, "gene": g, "cell_index": int(idx), "count": cmax})
    blib = bounded.library.to_numpy() + np.array([0] * len(bounded))
    for g in MARKERS:
        bounded[f"x_{g}"] = np.log1p(bounded[f"n_{g}"].to_numpy() * 1e4 / blib)
    bounded["module"] = bounded[[f"x_{g}" for g in MARKERS]].mean(1)
    bounded["core"] = (bounded[[f"n_{g}" for g in CORE]] > 0).sum(1)
    bound_persons = persons(bounded)
    rows += contrasts(bound_persons, "adversarial bound")
    shift = (
        bound_persons.set_index("patient_id")[["R1", "R2", "R3"]]
        - base.set_index("patient_id")[["R1", "R2", "R3"]]
    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "published_markers_missing_contrasts.csv", index=False)

    out = {
        "source_filters_stated": "cells with fewer than 200 genes or more than 50% mitochondrial reads removed; genes "
        "expressed in fewer than 3 cells removed",
        "release_structure": {
            "matrices": len(structure),
            "min_detected_genes_per_barcode": int(structure.min_detected_genes_per_barcode.min()),
            "max_mitochondrial_fraction": float(structure.max_mitochondrial_fraction.max()),
            "listed_genes_per_matrix_range": [
                int(structure.listed_genes.min()),
                int(structure.listed_genes.max()),
            ],
            "matrices_with_listed_zero_positive_genes": int((structure.listed_genes_0_positive > 0).sum()),
        },
        "affected_people": affected,
        "affected_ulcer_patients": affected_ulcer,
        "common_gene_module": {"genes": common, "positive_requires": common_core},
        "bound": {
            "added_detections": len(added),
            "max_shift": shift.abs().max().to_dict(),
            "affected_ulcer_shift": shift.loc[affected_ulcer].to_dict(orient="index"),
        },
    }
    (OUT / "published_markers_missing.json").write_text(json.dumps(out, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(
        table[
            [
                "analysis",
                "contrast",
                "readout",
                "mean_first",
                "mean_second",
                "ratio",
                "p_exact_mean_difference",
                "p_exact_mw",
                "p_welch",
            ]
        ]
        .round(4)
        .to_string()
    )
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
