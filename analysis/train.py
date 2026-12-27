"""Fit the topic model on the 76,461 discovery cells with the original settings and compare it with the trained model.

15 topics, 40,000 steps, batches of 512 cells, Adam with learning rate 0.001, seed 0. Writes work/topic_model.pt and
results/refit_same_seed.csv. Needs a GPU for the same random numbers as the original fit.
"""

import warnings

from common import *

warnings.filterwarnings("ignore")
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 40000

if __name__ == "__main__":
    cells = discovery_cells()
    counts, genes = discovery_counts()
    panel = select_genes(counts, genes, np.arange(counts.shape[0]))[1]
    print("same genes", set(panel) == set(PANEL), flush=True)
    X = library_normalize(counts[:, pd.Index(genes).get_indexer(PANEL)])  # stored gene order
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = TopicModel(X.shape[1], 15, 256).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for step in range(1, STEPS + 1):
        xb = to_gpu(X[rng.integers(0, X.shape[0], 512)])
        opt.zero_grad()
        loss = m(xb)["loss"]
        loss.backward()
        opt.step()
        if step == 1 or step % (STEPS // 10) == 0:
            print(step, round(float(loss.detach()), 4), flush=True)
    m.eval()
    torch.save(m.state_dict(), WORK / "topic_model.pt")
    r, pair = match_topics(BETA, beta(m))
    new = np.vstack([theta(m, to_gpu(X[s : s + 8192])) for s in range(0, X.shape[0], 8192)])
    old = cells[TOPICS].to_numpy()
    fib = cells.celltype.eq("fibroblast").to_numpy()
    person = cells.patient_id[fib].to_numpy()
    from scipy.stats import spearmanr

    rows = []
    for k in range(15):
        j = pair[k]
        a, b = (pd.Series(v).groupby(person).mean() for v in (old[fib, k], new[fib, j]))
        rows.append(
            dict(
                topic=k,
                matched_topic=j,
                gene_weight_correlation=r[k, j],
                cell_correlation=spearmanr(old[:, k], new[:, j])[0],
                person_mean_correlation=spearmanr(a, b)[0],
                largest_weight_difference=float(np.abs(old[:, k] - new[:, j]).max()),
            )
        )
    d = pd.DataFrame(rows)
    if STEPS == 40000:
        d.to_csv(RES / "refit_same_seed.csv", index=False)
    print(d.round(4).to_string())
