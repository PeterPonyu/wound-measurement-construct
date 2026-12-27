"""Replay the trained model on the released counts of GSE165816 and compare with the stored topic weights.

For each foot specimen: read counts, apply quality control, assign lineages, project through the encoder.
Writes results/replay.csv.
"""

import tarfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from common import *


def work(job):
    torch.set_num_threads(2)
    gsm, name, rows, labels, weights = job
    with tarfile.open(FOOT_TAR) as t:
        X, genes, _, _ = read_count_member(t.extractfile(name).read(), name.endswith(".gz"))
    keep = np.flatnonzero(qc_metrics(X, genes)[0])
    X = X[keep]
    lineage = frozen_gate(X, genes, load_marker_reference())[0]
    new = project_panel(align_panel(X, genes, PANEL)[0], frozen_model("cpu"))[0]
    return dict(
        specimen_accession=gsm,
        cells=len(keep),
        same_cells=bool(np.array_equal(keep, rows)),
        same_lineage=float((lineage == labels).mean()),
        largest_difference=float(np.abs(new - weights).max()),
    )


if __name__ == "__main__":
    stored = foot_cells()
    with tarfile.open(FOOT_TAR) as t:
        member = {re.search(r"GSM\d+", n).group(): n for n in t.getnames() if re.search(r"GSM\d+", n)}
    jobs = [
        (g, member[g], b.raw_row_0.to_numpy(), b.celltype.to_numpy(str), b[TOPICS].to_numpy(np.float32))
        for g, b in stored.groupby("gsm")
    ]
    with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as ex:
        out = pd.DataFrame(ex.map(work, jobs))
    out.to_csv(RES / "replay.csv", index=False)
    print(len(out), "specimens,", out.cells.sum(), "cells")
    print("same cells", out.same_cells.all(), "| same lineage", out.same_lineage.min())
    print("largest difference in any topic weight", out.largest_difference.max())
