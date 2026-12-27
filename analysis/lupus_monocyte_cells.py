"""Up to 800 random classical monocytes per person from processing cohort 4 of the lupus blood atlas."""

import time
from concurrent.futures import ProcessPoolExecutor

import h5py
from common import *

P = LUPUS
OUT = WORK / "lupus_cM"
OUT.mkdir(exist_ok=True)


def block(a):
    r0, r1, rows = a
    with h5py.File(P) as f:
        X = f["raw/X"]
        ip = X["indptr"][r0 : r1 + 1]
        d, i = X["data"][ip[0] : ip[-1]], X["indices"][ip[0] : ip[-1]]
        n = int(X.attrs["shape"][1])
    return sp.csr_matrix((d, i, ip - ip[0]), shape=(r1 - r0, n))[rows - r0]


if __name__ == "__main__":
    t = time.time()
    with h5py.File(P) as f:

        def cat(k):
            g = f["obs"][k]
            return pd.Categorical.from_codes(
                g["codes"][:], [x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]]
            ).astype(str)

        o = pd.DataFrame(
            {
                k: cat(k)
                for k in [
                    "donor_id",
                    "disease",
                    "Processing_Cohort",
                    "author_cell_type",
                    "library_uuid",
                    "sex",
                ]
            }
        )
        fn = f["raw/var"]["feature_name"]
        g = (
            np.array([x.decode() for x in fn["categories"][:]])[fn["codes"][:]]
            if isinstance(fn, h5py.Group)
            else np.array([x.decode() for x in fn[:]])
        )
        shape = f["raw/X"].attrs["shape"][:]
    o["row"] = np.arange(len(o))
    q = o[o.Processing_Cohort.eq("4.0") & o.author_cell_type.eq("cM")]
    q = (
        q.groupby("donor_id", group_keys=False)[q.columns.tolist()]
        .apply(lambda b: b.sample(min(800, len(b)), random_state=20261226))
        .sort_values("row")
        .reset_index(drop=True)
    )
    rows = q.row.to_numpy()
    print("cells", len(q), "people", q.donor_id.nunique(), "matrix", shape, flush=True)
    e = np.linspace(0, len(o), 97).astype(int)
    J = [
        (a, b, rows[(rows >= a) & (rows < b)])
        for a, b in zip(e[:-1], e[1:])
        if ((rows >= a) & (rows < b)).any()
    ]
    with ProcessPoolExecutor(8) as ex:
        X = sp.vstack(list(ex.map(block, J))).tocsr()
    assert np.allclose(X.data[: 10**6], np.round(X.data[: 10**6]))
    X = X.astype(np.int32)
    g = np.array([s.split("_ENSG")[0] for s in g.astype(str)])
    u, inv = np.unique(g, return_inverse=True)
    X = (
        X @ sp.csr_matrix((np.ones(len(g), np.int32), (np.arange(len(g)), inv)), shape=(len(g), len(u)))
    ).tocsr()
    keep, *_ = qc_metrics(X, u)
    keep = np.asarray(keep)
    keep = np.flatnonzero(keep) if keep.dtype == bool else keep
    X = X[keep].astype(np.int32)
    q = q.iloc[keep].reset_index(drop=True)
    q["library_size"] = np.asarray(X.sum(1)).ravel()
    sp.save_npz(OUT / "counts.npz", X, compressed=False)
    np.save(OUT / "genes.npy", u)
    q.to_parquet(OUT / "cells.parquet")
    cm = q[q.author_cell_type.eq("cM")].groupby(["donor_id", "disease"]).size().reset_index(name="n")
    print(
        "after QC",
        X.shape,
        "median UMI",
        q.library_size.median(),
        "cM",
        int(cm.n.sum()),
        "people with >=30 cM",
        cm[cm.n >= 30].disease.value_counts().to_dict(),
        "s",
        round(time.time() - t),
    )
