import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checks

rng = np.random.default_rng(0)


def test_shares_sum_to_one_and_follow_prevalence():
    person = np.repeat(np.arange(10), 500)
    high = rng.random(5000) < np.linspace(0.05, 0.9, 10)[person]
    s = checks.decompose(np.where(high, 0.8, 0.1), person, 0.5).iloc[0]
    assert s.prevalence == pytest.approx(1) and s.prevalence + s.intensity + s.covariance == pytest.approx(1)


def test_exact_rank_test_matches_scipy():
    v = rng.normal(size=11)
    r = checks.aggregate(v, np.arange(11), np.r_[np.ones(7), np.zeros(4)], 1)
    q = mannwhitneyu(v[:7], v[7:], method="exact")
    assert r["p_rank"] == pytest.approx(q.pvalue) and r["auc"] == pytest.approx(q.statistic / 28)


def test_repeated_cells_do_not_add_people():
    v, g = rng.normal(size=11), np.r_[np.ones(7), np.zeros(4)]
    one = checks.aggregate(v, np.arange(11), g, 1)
    many = checks.aggregate(np.repeat(v, 50), np.repeat(np.arange(11), 50), np.repeat(g, 50), 1)
    assert many["people"] == (7, 4) and one["p_mean"] == pytest.approx(many["p_mean"])


def test_search_is_calibrated():
    g = np.r_[np.ones(7), np.zeros(4)]
    p = [checks.calibrate(np.exp(rng.normal(size=(11, 15))), np.arange(11), g, 1)["p"] for _ in range(400)]
    assert 0.02 < np.mean(np.array(p) < 0.05) < 0.09


def test_attributions_sum_to_the_change():
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Linear(20, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    x, base = rng.random((5, 20)), np.zeros(20)
    a = checks.attribute(net, x, base, k=1)
    f = lambda z: torch.softmax(net(torch.tensor(z, dtype=torch.float32)), -1)[..., 1].detach().numpy()
    assert a.sum() == pytest.approx(float((f(x) - f(base)).mean()), abs=1e-4)
