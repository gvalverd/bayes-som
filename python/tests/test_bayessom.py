import numpy as np
import pytest

from bayessom import BayesSOM, TwoLayerBayesSOM, grid
from bayessom.stats import sufficient_stats

FAST = {"n_iter": 200, "burn_in": 100, "thin": 4, "warmup_fixed_ell": 40}


def mixture(n=600, seed=1):
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0, 0], [6, 0, 0], [0, 6, 0], [6, 6, 3]], float)
    lab = rng.integers(0, 4, n)
    return centres[lab] + rng.normal(0, 0.6, (n, 3)), lab


def test_grid_hex_neighbours_at_distance_one():
    c = grid.coordinates(4, 5, "hexagonal")
    d = grid.distances(c)
    nb = grid.neighbours(d)
    assert nb.sum(1).max() == 6          # un nodo interior tiene seis vecinos
    assert np.allclose(d[nb], 1.0)


def test_correlation_positive_definite():
    d = grid.distances(grid.coordinates(6, 6))
    for ell in grid.default_ell_grid(6, 6):
        np.linalg.cholesky(grid.correlation(d, ell))


def test_sufficient_stats_brute_force_and_weights():
    rng = np.random.default_rng(0)
    x, z, w = rng.normal(size=(50, 3)), rng.integers(0, 4, 50), rng.normal(size=(4, 3))
    v = rng.uniform(0.5, 2, 50)
    n, s, q = sufficient_stats(x, z, v, w, 4)
    for k in range(4):
        assert np.isclose(n[k], v[z == k].sum())
        assert np.allclose(s[k], (x[z == k] * v[z == k, None]).sum(0))
    assert np.allclose(q, (v[:, None] * (x - w[z]) ** 2).sum(0))
    # peso 2 equivale a duplicar el punto
    n2, s2, _ = sufficient_stats(np.vstack([x, x[:1]]), np.append(z, z[0]),
                                 np.append(v, v[0]), w, 4)
    v_b = v.copy()
    v_b[0] *= 2
    n3, s3, _ = sufficient_stats(x, z, v_b, w, 4)
    assert np.allclose(n2, n3) and np.allclose(s2, s3)


def test_recovers_mixture_and_orders_map():
    x, lab = mixture()
    som = BayesSOM(6, 6, random_state=3, **FAST).fit(x)
    node = som.predict(x)
    # cada componente de la mezcla cae sobre todo en sus propios nodos
    purity = np.mean([np.bincount(lab[node == k]).max() / (node == k).sum()
                      for k in np.unique(node)])
    assert purity > 0.95
    assert som.topology_preservation() > 0.5
    assert som.topographic_error(x) < 0.35
    assert som.quantization_error(x) < 1.5
    assert np.isfinite(som.ell_posterior_).all()
    c = som.node_correlation()
    assert np.allclose(c, c.T)
    np.linalg.cholesky(c)


def test_unknown_profile_flags_far_points_only():
    x, _ = mixture()
    som = BayesSOM(5, 5, random_state=2, **FAST).fit(x)
    assert som.unknown_profile(np.array([[30.0, -30.0, 30.0]])).all()
    assert som.unknown_profile(x).mean() < 0.05


def test_soft_membership_sums_to_one_and_is_reproducible():
    x, _ = mixture(200)
    a = BayesSOM(4, 4, random_state=7, **FAST).fit(x).predict_proba(x[:10])
    b = BayesSOM(4, 4, random_state=7, **FAST).fit(x).predict_proba(x[:10])
    assert np.allclose(a.sum(1), 1)
    assert np.allclose(a, b)


def test_two_layer_protects_small_stratum():
    rng = np.random.default_rng(5)
    big = rng.normal(0, 1, (950, 2))
    small = rng.normal([2.0, 2.0], 0.4, (50, 2))   # estrato pequeño pegado al grande
    x = np.vstack([big, small])
    strata = np.array([0] * 950 + [1] * 50)
    one = BayesSOM(6, 6, random_state=1, **FAST).fit(x)
    two = TwoLayerBayesSOM(first={"rows": 3, "cols": 3, **FAST},
                           second={"rows": 6, "cols": 6, **FAST}).fit(x, strata)
    def contamination(nodes):
        """Proporción media de puntos del estrato grande en los nodos del pequeño."""
        return np.mean([(strata[nodes == nodes[i]] == 0).mean() for i in range(950, 1000)])

    c_one = contamination(one.predict(x))
    c_two = contamination(two.predict(x, strata))
    assert c_two < 0.05 < c_one


def test_input_validation():
    with pytest.raises(ValueError):
        BayesSOM(burn_in=10, n_iter=10)
    with pytest.raises(ValueError):
        BayesSOM(**FAST).fit(np.ones((5, 2)), sample_weight=np.zeros(5))
