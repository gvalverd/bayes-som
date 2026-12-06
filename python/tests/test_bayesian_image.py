"""Imagen bayesiana: distancias entre imágenes de pertenencia (variantes a y b, Wasserstein, IMED)."""
import numpy as np
import pytest

from bayessom import BayesSOM, grid
from bayessom.quality import (
    bayesian_report,
    expected_distance,
    hard_membership,
    imed_distance,
    joint_image_distance,
    membership_images,
    node_cost,
    wasserstein_distance,
)

TOY = np.array([[9, 8, 9], [8, 8, 8], [8, 7, 7],
                [8, 9, 8], [8, 7, 8], [7, 8, 6],
                [7, 7, 7], [7, 6, 5], [5, 5, 5]], float)
COORDS = grid.coordinates(3, 3)


def random_images(n, k, seed=0):
    p = np.random.default_rng(seed).dirichlet(np.full(k, 0.5), n)
    return p / p.sum(1, keepdims=True)


@pytest.mark.parametrize("cost", ["delta", "graph", "map"])
def test_hard_images_reduce_to_cost_between_winners(cost):
    c = node_cost(TOY, COORDS, cost)
    win = np.array([0, 8, 4, 0])
    img = hard_membership(win, 9)
    expected = c[np.ix_(win, win)]
    assert np.allclose(expected_distance(img, c), expected)
    assert np.allclose(wasserstein_distance(img, c), expected, atol=1e-9)


def test_expected_distance_centred_has_zero_diagonal_and_is_symmetric():
    p = random_images(6, 9)
    c = node_cost(TOY, COORDS, "delta")
    d = expected_distance(p, c)
    assert np.allclose(d, d.T) and np.all(np.diag(d) > 0)
    dc = expected_distance(p, c, centred=True)
    assert np.allclose(np.diag(dc), 0)


def test_joint_variant_is_zero_without_overlap():
    img = hard_membership(np.array([0, 8]), 9)
    d = joint_image_distance(img, node_cost(TOY, COORDS, "delta"))
    assert d[0, 1] == 0.0


def test_sinkhorn_divergence_approximates_exact_wasserstein():
    p = random_images(5, 9, seed=3)
    c = node_cost(TOY, COORDS, "map")
    approx = wasserstein_distance(p, c, reg=0.005, n_iter=3000)
    exact = wasserstein_distance(p, c, exact=True)
    assert np.allclose(np.diag(approx), 0) and np.allclose(approx, approx.T)
    assert np.max(np.abs(approx - exact)) < 0.05 * c.max()


def test_imed_with_identity_is_euclidean_and_with_correlation_is_a_metric():
    p = random_images(5, 9, seed=1)
    eucl = np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))
    assert np.allclose(imed_distance(p, np.eye(9)), eucl)
    d = imed_distance(p, grid.correlation(grid.distances(COORDS), 1.5))
    assert np.allclose(np.diag(d), 0) and np.all(d[np.triu_indices(5, 1)] > 0)


def test_membership_images_validate_and_fall_back_to_winners():
    class NoProba:
        weights_mean_ = TOY

        def predict(self, x):
            return np.zeros(len(x), int)

    img = membership_images(NoProba(), np.zeros((3, 3)))
    assert np.allclose(img, hard_membership(np.zeros(3, int), 9))

    class BadProba(NoProba):
        def predict_proba(self, x):
            return np.full((len(x), 9), 0.5)

    with pytest.raises(ValueError):
        membership_images(BadProba(), np.zeros((2, 3)))


def test_bayesian_report_on_fitted_map():
    rng = np.random.default_rng(1)
    centres = np.array([[0, 0, 0], [6, 0, 0], [0, 6, 0], [6, 6, 3]], float)
    x = centres[rng.integers(0, 4, 400)] + rng.normal(0, 0.6, (400, 3))
    som = BayesSOM(6, 6, n_iter=200, burn_in=100, thin=4, warmup_fixed_ell=40, random_state=3).fit(x)
    rep = bayesian_report(som, x, sample=120)
    names = {"image_thesis", "image_membership", "image_membership_joint", "graph_expected",
             "imed", "wasserstein"}
    assert names <= set(rep) and rep["settings"]["soft_membership"]
    for name in names:
        assert -1 <= rep[name]["spearman"] <= 1
    assert rep["graph_expected"]["spearman"] > 0.5
    assert rep["wasserstein"]["spearman"] > 0.5
