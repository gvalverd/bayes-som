"""Variantes de la segunda capa (B18) y stress con escala óptima."""

import numpy as np
import pytest

from bayessom import TwoLayerBayesSOM
from bayessom.quality import conservation

FAST = {"n_iter": 120, "burn_in": 60, "thin": 4, "warmup_fixed_ell": 20}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    a = rng.normal([0, 0], 0.5, (300, 2))
    b = rng.normal([3, 0], 0.5, (300, 2))
    rare = rng.normal([3, 0.4], 0.1, (20, 2))
    x = np.vstack([a, b, rare])
    strata = np.array([0] * 300 + [1] * 300 + [1] * 20)
    return x, strata


@pytest.fixture(scope="module")
def base(data):
    x, strata = data
    return TwoLayerBayesSOM(first={"rows": 3, "cols": 3, **FAST},
                            second={"rows": 4, "cols": 4, **FAST}).fit(x, strata)


@pytest.mark.parametrize("options", [
    {"second": {"rows": 5, "cols": 5}},                  # V1
    {"weighting": "uniform"},                            # V2
    {"weighting": "rare"},                               # V2
    {"second_noise": 0.01},                              # V3
    {"representation": "draws", "n_draws": 5},           # V5
    {"representation": "whiten"},                        # V5
    {"representation": "mean_sd"},                       # V5
])
def test_variants_give_valid_memberships(base, data, options):
    x, strata = data
    model = base.refit_second(**options)
    assert model.first_ is base.first_                   # la primera capa no se reajusta
    p = model.predict_proba(x, strata)
    k = model.second_.rows * model.second_.cols
    assert p.shape == (x.shape[0], k)
    assert np.allclose(p.sum(1), 1)
    assert model.weights_mean_.shape == (k, 2)
    lo, hi = x.min(0) - 1, x.max(0) + 1                   # prototipos en la escala de los datos
    assert np.all((model.weights_mean_ > lo) & (model.weights_mean_ < hi))


def test_rare_weighting_favours_small_nodes(base):
    model = base.refit_second(weighting="rare")
    w = model._weights()
    totals = [w[h].sum() for h in model.strata_]
    assert np.allclose(totals, totals[0])               # cada estrato pesa lo mismo
    n = model.node_n_[1]
    assert w[1][n.argmin()] > w[1][n.argmax()]


def test_low_noise_prior(base):
    model = base.refit_second(second_noise=0.01)
    pr = model.second_.priors
    assert pr.b_tau / (pr.a_tau - 1) == pytest.approx(0.01)
    assert base.second_.priors.a_tau == 1.0             # el modelo original no cambia


def test_whitener_normalises_within_node_spread(base):
    model = base.refit_second(representation="whiten")
    c = model.within_cov_
    vals = np.linalg.eigvalsh(c)
    ridge = model.whiten_ridge * vals.max()
    w = model.whitener_
    assert np.allclose(w.T @ (c + ridge * np.eye(2)) @ w, np.eye(2))


def test_hierarchical_label(base, data):
    x, strata = data
    lab = base.predict_hierarchical(x, strata)
    assert np.array_equal(lab.stratum, strata)
    assert np.array_equal(lab.node2, base.predict(x, strata))
    assert lab.node1.max() < 9


def test_invalid_options(base):
    with pytest.raises(ValueError):
        TwoLayerBayesSOM(representation="nope")
    with pytest.raises(ValueError):
        base.refit_second(weighting="nope")
    with pytest.raises(TypeError):
        base.refit_second(colour="red")


def test_stress_is_scale_free():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3))
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    assert conservation(x, 0.1 * d).stress_scaled == pytest.approx(0, abs=1e-12)
    noisy = d + rng.uniform(0, 0.5, d.shape)
    noisy = (noisy + noisy.T) / 2
    s1 = conservation(x, noisy).stress_scaled
    assert conservation(x, 7 * noisy).stress_scaled == pytest.approx(s1)
    assert 0 < s1 < 1
