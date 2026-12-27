"""Counts of the 33 foot specimens as sparse files (all released cells, no filtering)."""

import re
import tarfile
from concurrent.futures import ProcessPoolExecutor

from common import *

TAR = FOOT_TAR
OUT = WORK / "counts"
OUT.mkdir(parents=True, exist_ok=True)


def work(a):
    torch.set_num_threads(1)
    with tarfile.open(TAR) as t:
        d = t.extractfile(a[1]).read()
    X, g, b, _ = read_count_member(d, a[1].endswith(".gz"), 256, None)
    sp.save_npz(OUT / f"{a[0]}.npz", X, compressed=False)
    np.savez(OUT / f"{a[0]}_names.npz", genes=np.asarray(g).astype(str), barcodes=np.asarray(b).astype(str))
    return X.shape


if __name__ == "__main__":
    want = set(foot_cells().gsm)
    with tarfile.open(TAR) as t:
        mem = [
            (re.search(r"GSM\d+", m.name).group(), m.name)
            for m in t.getmembers()
            if m.isfile() and re.search(r"GSM\d+", m.name)
        ]
    mem = [m for m in mem if m[0] in want]
    assert len(mem) == 33
    with ProcessPoolExecutor(12) as ex:
        s = list(ex.map(work, mem))
    print("specimens", len(s), "cells", sum(x[0] for x in s))
