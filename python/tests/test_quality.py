"""Distancias de imagen y de grafo de la tesis (sección 5.3), con su ejemplo de juguete."""
import numpy as np

from bayessom import BayesSOM, grid
from bayessom.quality import graph_distance, image_distance, intensity, node_graph, thesis_report

# Ejemplo de juguete de la tesis (5.3.3): mapa 3 x 3 con estos pesos
TOY = np.array([[9, 8, 9], [8, 8, 8], [8, 7, 7],
                [8, 9, 8], [8, 7, 8], [7, 8, 6],
                [7, 7, 7], [7, 6, 5], [5, 5, 5]], float)
COORDS = grid.coordinates(3, 3)


def test_toy_image_of_node_11_matches_thesis():
    img = intensity(COORDS, np.array([0, 8]))
    assert np.allclose(img[0].reshape(3, 3), [[1, .75, .5], [.75, .5, .25], [.5, .25, .25]])
    assert np.allclose(img[1].reshape(3, 3), [[.25, .25, .5], [.25, .5, .75], [.5, .75, 1]])


def test_toy_graph_path_of_the_thesis_and_shortest_path():
    g = node_graph(TOY, COORDS).toarray()
    path = [0, 1, 2, 5, 8]          # (1,1) (1,2) (1,3) (2,3) (3,3), el camino del ejemplo
    length = sum(g[a, b] for a, b in zip(path[:-1], path[1:], strict=True))
    assert abs(length - 8.2984) < 0.01   # valor de la tesis
    shortest = graph_distance(TOY, COORDS, np.array([0, 8]))[0, 1]
    assert shortest <= length + 1e-9


def test_image_distance_properties():
    win = np.array([0, 8, 0])
    d = image_distance(TOY, COORDS, win)
    assert np.allclose(d, d.T)
    assert d[0, 2] > 0                      # sin centrar no es una métrica: d(x, x) > 0
    dc = image_distance(TOY, COORDS, win, centred=True)
    assert np.allclose(np.diag(dc), 0) and abs(dc[0, 2]) < 1e-12
    assert dc[0, 1] > 0


def test_thesis_report_on_fitted_map():
    rng = np.random.default_rng(1)
    centres = np.array([[0, 0, 0], [6, 0, 0], [0, 6, 0], [6, 6, 3]], float)
    x = centres[rng.integers(0, 4, 400)] + rng.normal(0, 0.6, (400, 3))
    som = BayesSOM(6, 6, n_iter=200, burn_in=100, thin=4, warmup_fixed_ell=40, random_state=3).fit(x)
    rep = thesis_report(som, x, sample=200)
    assert rep["graph"]["spearman"] > 0.5
    # la distancia de imagen tal cual (no centrada) conserva peor el orden que la centrada
    centred = thesis_report(som, x, sample=200, centred=True)
    assert centred["image"]["spearman"] > max(0.5, rep["image"]["spearman"])
    assert thesis_report(som, x, sample=100, path="mst")["graph"]["sum_abs_diff"] > 0


def test_energy_image_distance_is_a_metric_and_beats_raw_gd():
    """GD*: cero en la diagonal, ≥ 0 sin recortar, desigualdad triangular, y en un mapa
    perfecto ordena las distancias mucho mejor que la GD de la tesis sin centrar."""
    from bayessom import grid
    from bayessom.quality import (
        _centre,
        conservation,
        delta_matrix,
        energy_image_distance,
        image_distance,
        intensity,
    )
    for topology in ("rectangular", "hexagonal"):
        c = grid.coordinates(8, 8, topology)
        w = c.astype(float) / 8                       # mapa perfecto: pesos = posición
        win = np.arange(len(c))
        img = intensity(c, win)
        cost = delta_matrix(w, c)
        p = img / img.sum(1, keepdims=True)
        assert _centre(p @ cost @ p.T).min() > -1e-12  # tipo negativo: no hace falta recortar
        d = energy_image_distance(img, cost)
        assert np.allclose(np.diag(d), 0) and np.allclose(d, d.T)
        assert (d[:, None, :] - d[:, :, None] - d[None, :, :]).max() < 1e-12
        x = w
        raw = conservation(x, image_distance(w, c, win)).spearman
        fixed = conservation(x, d).spearman
        assert fixed > raw + 0.3


def test_grid_cost_makes_gdstar_a_metric_without_weights():
    """Coste euclídeo en el mapa (β = 0): GD* > 0 entre imágenes distintas, incluso entre
    dos imágenes de un solo nodo, y desigualdad triangular, sin mirar los pesos."""
    from bayessom import grid
    from bayessom.quality import energy_image_distance, node_cost
    rng = np.random.default_rng(3)
    for topology in ("rectangular", "hexagonal"):
        c = grid.coordinates(6, 6, topology)
        cost = node_cost(np.zeros((len(c), 2)), c, "grid")
        p = np.vstack([np.eye(len(c))[:5], rng.dirichlet(np.ones(len(c)), 20)])
        d = energy_image_distance(p, cost)
        off = d[~np.eye(len(p), dtype=bool)]
        assert off.min() > 1e-6
        assert (d[:, None, :] - d[:, :, None] - d[None, :, :]).max() < 1e-12
