"""Valores de referencia de python/src/bayessom/quality.py para la paridad de Scala (B13).

    python fixtures/make_quality_fixtures.py

Escribe fixtures/quality_expected.json. Todas las entradas son matrices pequeñas fijas,
construidas con fórmulas deterministas (sin generador aleatorio), y van dentro del propio
JSON junto con las salidas, para que Scala lea exactamente los mismos números. La prueba
QualitySuite (scala/src/test) los compara con tolerancia 1e-9 (1e-6 en Sinkhorn).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from bayessom import grid
from bayessom.quality import (
    conservation,
    delta_matrix,
    expected_distance,
    graph_distance,
    grid_kernel,
    hard_membership,
    image_distance,
    imed_distance,
    intensity,
    joint_image_distance,
    node_cost,
    node_graph,
    wasserstein_distance,
)

HERE = Path(__file__).resolve().parent

# Ejemplo de juguete de la tesis (5.3.3), el mismo que python/tests/test_quality.py
TOY = np.array([[9, 8, 9], [8, 8, 8], [8, 7, 7],
                [8, 9, 8], [8, 7, 8], [7, 8, 6],
                [7, 7, 7], [7, 6, 5], [5, 5, 5]], float)


def images(n: int, k: int) -> np.ndarray:
    """Imágenes fijas: p_ik ∝ (1 + (3i + 5k) mod 7)², con algún cero para probar el soporte parcial."""
    i, kk = np.meshgrid(np.arange(n), np.arange(k), indexing="ij")
    p = (1.0 + (3 * i + 5 * kk) % 7) ** 2
    p[(i + kk) % 4 == 0] = 0.0
    return p / p.sum(1, keepdims=True)


def points(n: int, d: int) -> np.ndarray:
    """Puntos fijos en el espacio original para ``conservation``."""
    i, j = np.meshgrid(np.arange(n), np.arange(d), indexing="ij")
    return np.sin(1.0 + i * 0.7 + j * 1.3) * (2.0 + j) + 0.1 * i


def case(weights: np.ndarray, coords: np.ndarray, winners: np.ndarray, n_img: int) -> dict:
    k = weights.shape[0]
    p = images(n_img, k)
    x = points(winners.size, 3)
    delta = node_cost(weights, coords, "delta")
    graph = node_cost(weights, coords, "graph")
    cmap = node_cost(weights, coords, "map")
    corr = grid.correlation(grid.distances(coords), 1.5)
    img_d = image_distance(weights, coords, winners)
    gra_d = graph_distance(weights, coords, winners)
    return {
        "weights": weights, "coords": coords, "winners": winners, "images": p, "x": x,
        "x_images": points(n_img, 3),
        "intensity": intensity(coords, winners),
        "delta_05": delta_matrix(weights, coords, 0.5),
        "delta_03": delta_matrix(weights, coords, 0.3),
        "image_distance": img_d,
        "image_distance_centred": image_distance(weights, coords, winners, centred=True),
        "image_distance_alpha03": image_distance(weights, coords, winners, alpha=0.3),
        "node_graph": node_graph(weights, coords).toarray(),
        "node_graph_diagonals": node_graph(weights, coords, diagonals=True).toarray(),
        "graph_distance": gra_d,
        "graph_distance_diagonals": graph_distance(weights, coords, winners, diagonals=True),
        "graph_distance_mst": graph_distance(weights, coords, winners, path="mst"),
        "node_cost_delta": delta, "node_cost_graph": graph, "node_cost_map": cmap,
        "node_cost_graph_diagonals": node_cost(weights, coords, "graph", diagonals=True),
        "hard_membership": hard_membership(winners, k),
        "expected_delta": expected_distance(p, delta),
        "expected_delta_centred": expected_distance(p, delta, centred=True),
        "expected_graph_centred": expected_distance(p, graph, centred=True),
        "joint_delta": joint_image_distance(p, delta),
        "wasserstein_delta": wasserstein_distance(p, delta),
        "wasserstein_map": wasserstein_distance(p, cmap),
        "wasserstein_map_exact": wasserstein_distance(p, cmap, exact=True),
        "wasserstein_delta_exact": wasserstein_distance(p, delta, exact=True),
        "wasserstein_hard_delta": wasserstein_distance(hard_membership(winners, k), delta),
        "grid_kernel": grid_kernel(coords),
        "grid_kernel_s2": grid_kernel(coords, 2.0),
        "correlation_15": corr,
        "imed_identity": imed_distance(p, np.eye(k)),
        "imed_correlation": imed_distance(p, corr),
        "imed_kernel": imed_distance(p, grid_kernel(coords)),
        # Con ganadores repetidos, la imagen y el grafo tienen empates exactos en teoría que el
        # redondeo rompe al azar (y Spearman depende de cómo): se redondean a 10 decimales.
        "conservation_image": conservation(x, np.round(img_d, 10)).__dict__,
        "conservation_graph": conservation(x, np.round(gra_d, 10)).__dict__,
        # imágenes blandas sin empates: sin redondear
        "conservation_expected": conservation(
            points(n_img, 3), expected_distance(p, delta, centred=True)).__dict__,
    }


def to_json(obj):
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main() -> None:
    hex_coords = grid.coordinates(3, 4, "hexagonal")
    kk = np.arange(12)
    hex_weights = np.column_stack([np.cos(kk * 0.9) * 3, np.sin(kk * 0.4) * 2 + kk * 0.3, (kk % 5) * 0.8])
    out = {
        "toy": case(TOY, grid.coordinates(3, 3), np.array([0, 8, 4, 0, 2, 6]), 5),
        "hex": case(hex_weights, hex_coords, np.array([0, 11, 5, 6, 0, 3, 9]), 4),
    }
    path = HERE / "quality_expected.json"
    path.write_text(json.dumps(to_json(out), indent=1), encoding="utf-8")
    print(f"escrito {path}")


if __name__ == "__main__":
    main()
