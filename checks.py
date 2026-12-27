"""Four checks for a score derived from a learned single-cell programme.

1  decompose   how much of the variation between people is prevalence and how much is intensity
2  attribute   which input genes the encoder uses, against a stated reference
3  aggregate   exact tests with the person as unit
4  calibrate   how often the search over programmes finds an effect this large when labels are exchanged

Needs numpy and pandas; `attribute` also needs PyTorch. See example.py.
"""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd


def decompose(score, person, cut, cuts=None):
    """Shares of the variance of the person means from prevalence, intensity and their covariance.

    A high correlation of mean and above-cut fraction does not establish a cell state: skewed continuous
    scores produce it as well.
    """
    d = pd.DataFrame({"y": np.asarray(score, float), "person": np.asarray(person)})
    rows = []
    for c in [cut] if cuts is None else sorted({cut, *cuts}):
        high = d.y > c
        if high.all() or not high.any():
            continue
        low_mean, high_mean = d.y[~high].mean(), d.y[high].mean()
        t = d.assign(high=high).groupby("person").agg(mean=("y", "mean"), fraction=("high", "mean"))
        prevalence = (1 - t.fraction) * low_mean + t.fraction * high_mean
        intensity = t["mean"] - prevalence
        total = t["mean"].var(ddof=0)
        a, b = prevalence.var(ddof=0) / total, intensity.var(ddof=0) / total
        rows.append(dict(cut=c, prevalence=a, intensity=b, covariance=1 - a - b))
    return pd.DataFrame(rows)


def attribute(encoder, cells, reference, k=0, steps=128):
    """Integrated gradients of the weight of programme k (softmax of the encoder output), averaged over cells."""
    import torch

    x, base = torch.as_tensor(cells, dtype=torch.float32), torch.as_tensor(reference, dtype=torch.float32)
    weight = torch.ones(steps + 1)
    weight[0] = weight[-1] = 0.5
    grad = torch.zeros_like(x)
    for a, w in zip(torch.linspace(0, 1, steps + 1), weight / steps):
        z = (base + a * (x - base)).requires_grad_(True)
        grad += w * torch.autograd.grad(torch.softmax(encoder(z), -1)[:, k].sum(), z)[0]
    return ((x - base) * grad).mean(0).detach().numpy()


def _exchanges(label, draws, seed):
    """All exchanges of labels between people, or random ones when there are more than `draws`."""
    n, n1 = len(label), int(label.sum())
    if comb(n, n1) <= draws:
        return np.array([np.isin(np.arange(n), c) for c in combinations(range(n), n1)])
    r = np.random.default_rng(seed)
    return np.vstack([label] + [r.permutation(label) for _ in range(draws)])


def aggregate(value, person, group, positive, draws=20000, seed=0):
    """Mean per person, difference between groups, AUC and exact (or permutation) p values."""
    t = pd.DataFrame({"v": np.asarray(value, float), "person": np.asarray(person), "g": np.asarray(group)})
    assert (t.groupby("person").g.nunique() == 1).all(), "a person must belong to one group"
    p = t.groupby("person").agg(v=("v", "mean"), g=("g", "first"))
    y, v = p.g.eq(positive).to_numpy(), p.v.to_numpy()
    H, n1, n = _exchanges(y, draws, seed), y.sum(), len(y)
    rank = pd.Series(v).rank().to_numpy()
    diff = lambda h: h @ v / n1 - (~h) @ v / (n - n1)
    auc = lambda h: (h @ rank - n1 * (n1 + 1) / 2) / (n1 * (n - n1))
    d, a = diff(y), auc(y)
    p_mean = float((np.abs(diff(H)) >= abs(d) - 1e-12).mean())
    p_rank = float((np.abs(auc(H) - 0.5) >= abs(a - 0.5) - 1e-12).mean())
    return dict(people=(int(n1), int(n - n1)), difference=float(d), auc=float(a), p_mean=p_mean, p_rank=p_rank)


def calibrate(programmes, person, group, positive, draws=20000, seed=0):
    """Largest ratio of group means over all programmes, compared with its values under exchanged labels.

    programmes: cells (or people) by programmes, non-negative. Returns the selected programme and its calibrated p.
    """
    d = pd.DataFrame(np.asarray(programmes, float)).groupby(np.asarray(person)).mean()
    y = pd.Series(np.asarray(group)).groupby(np.asarray(person)).first()[d.index].eq(positive).to_numpy()
    V, n1, n = d.to_numpy(), y.sum(), len(y)
    ratio = lambda h: (h @ V / n1) / ((~h) @ V / (n - n1))
    observed, null = ratio(y), ratio(_exchanges(y, draws, seed)).max(1)
    k = int(observed.argmax())
    p = float((null >= observed[k] - 1e-12).mean())
    return dict(programme=k, ratio=float(observed[k]), median_best_ratio=float(np.median(null)), p=p)
