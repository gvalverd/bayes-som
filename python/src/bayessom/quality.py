"""Conservación del espacio métrico: distancias de imagen y de grafo de la tesis (v0.2).

Reproduce la sección 5.3 de G. Valverde, *Desarrollo de sistemas expertos con
programación funcional y metodología Big Data* (tesis doctoral, UCM, 2023), con la
distancia de imagen tomada de Utsugi (1997). Funciona con cualquier SOM: basta con los
pesos de los nodos, sus coordenadas en el mapa y el nodo ganador de cada punto.

Idea: la calidad de un mapa es lo bien que conserva las distancias entre puntos. Se
compara la matriz de distancias euclídeas entre puntos en el espacio original con la
matriz de distancias "a través del mapa" entre sus representantes:

- **distancia de imagen**: cada punto se ve como una imagen del mapa cuya intensidad
  decae con la distancia (Manhattan) al nodo ganador (1, 0,75, 0,5, 0,25); la distancia
  entre dos puntos es la media ponderada, sobre todos los pares de nodos, de
  δ = α · distancia en el mapa + β · distancia entre pesos;
- **distancia de grafo**: el mapa es un grafo (vecinos inmediatos, con o sin diagonales)
  cuyas aristas pesan la distancia entre los pesos de sus nodos; la distancia entre dos
  puntos es la del camino más corto entre sus nodos ganadores.

Ambigüedades del texto original y cómo se resuelven aquí (todas configurables):

1. La tesis dice "algoritmo de Kruskal" para el camino más corto. Kruskal construye el
   árbol de expansión mínimo, no caminos mínimos. Por defecto se usa el camino más corto
   en el grafo (Dijkstra); ``path="mst"`` usa el camino dentro del árbol de Kruskal.
2. La tesis no fija la norma con que se comparan las dos matrices. Se informan la suma de
   diferencias absolutas (escala original), la de Frobenius con las dos matrices
   reescaladas a media 1 (comparable entre mapas) y la correlación de Spearman.
3. La distancia de imagen no es una métrica: d(x, x) > 0, porque suma todos los pares de
   nodos. ``centred=True`` resta la media de los dos términos propios,
   d(x, y) - (d(x, x) + d(y, y)) / 2, que sí vale 0 en la diagonal.
4. La tabla de pesos λ de la ecuación (10) tiene erratas (0,565 y 0,2): son los productos
   de las intensidades (0,75² = 0,5625 y 0,5² = 0,25), que es lo que se implementa.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.stats import spearmanr

THESIS_LEVELS = (1.0, 0.75, 0.5, 0.25)


def _grid_index(coords: np.ndarray) -> np.ndarray:
    """Coordenadas enteras (fila, columna) para la distancia de Manhattan en el mapa."""
    c = np.asarray(coords, float)
    if np.allclose(c, np.round(c)):
        return np.round(c).astype(int)
    # rejilla hexagonal: se recupera (fila, columna) del orden de los nodos
    rows = np.unique(np.round(c[:, 0], 6))
    r = np.searchsorted(rows, np.round(c[:, 0], 6))
    col = np.floor(c[:, 1]).astype(int)
    return np.column_stack([r, col])


def intensity(coords: np.ndarray, winners: np.ndarray, levels=THESIS_LEVELS) -> np.ndarray:
    """Imagen de cada punto, (n, K): intensidad según la distancia Manhattan al ganador."""
    g = _grid_index(coords)
    manhattan = np.abs(g[winners][:, None, :] - g[None, :, :]).sum(-1)
    lv = np.asarray(levels, float)
    return lv[np.minimum(manhattan, len(lv) - 1)]


def delta_matrix(weights: np.ndarray, coords: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """δ(k, l) = α · d_D(k, l) + β · GR(k, l), con β = 1 - α.

    d_D es la distancia Manhattan en el mapa dividida por el lado del mapa (N) y GR la
    distancia euclídea entre pesos dividida por la máxima, como "distancia euclídea
    normalizada" de la tesis.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha debe estar en [0, 1]")
    g = _grid_index(coords)
    side = int(g.max(0).max()) + 1
    d_map = np.abs(g[:, None, :] - g[None, :, :]).sum(-1) / side
    w = np.asarray(weights, float)
    d_w = np.sqrt(((w[:, None, :] - w[None]) ** 2).sum(-1))
    gr = d_w / d_w.max() if d_w.max() > 0 else d_w
    return alpha * d_map + (1 - alpha) * gr


def image_distance(weights, coords, winners, alpha: float = 0.5, centred: bool = False,
                   levels=THESIS_LEVELS) -> np.ndarray:
    """Matriz (n, n) de distancias de imagen: GD = 2 / (K (K - 1)) · I Δ Iᵀ."""
    k = np.asarray(weights).shape[0]
    img = intensity(coords, winners, levels)
    d = 2.0 / (k * (k - 1)) * img @ delta_matrix(weights, coords, alpha) @ img.T
    if centred:
        diag = np.diag(d)
        d = d - (diag[:, None] + diag[None, :]) / 2
    return d


def node_graph(weights, coords, diagonals: bool = False) -> csr_matrix:
    """Grafo del mapa: aristas entre vecinos inmediatos, con peso la distancia entre pesos."""
    c = np.asarray(coords, float)
    d_grid = np.sqrt(((c[:, None, :] - c[None]) ** 2).sum(-1))
    limit = np.sqrt(2) + 1e-9 if diagonals else 1.0 + 1e-9
    adj = (d_grid > 0) & (d_grid <= limit)
    w = np.asarray(weights, float)
    d_w = np.sqrt(((w[:, None, :] - w[None]) ** 2).sum(-1))
    # un peso 0 se confundiría con "sin arista" en la matriz dispersa
    return csr_matrix(np.where(adj, np.maximum(d_w, 1e-12), 0.0))


def graph_distance(weights, coords, winners, diagonals: bool = False, path: str = "shortest") -> np.ndarray:
    """Matriz (n, n): longitud del camino entre los nodos ganadores de cada par de puntos."""
    g = node_graph(weights, coords, diagonals)
    if path == "mst":
        g = minimum_spanning_tree(g)
    elif path != "shortest":
        raise ValueError("path debe ser 'shortest' o 'mst'")
    sp = shortest_path(g, directed=False)
    return sp[np.ix_(winners, winners)]


@dataclass
class MetricConservation:
    """Comparación entre la matriz de distancias originales y la del mapa."""
    sum_abs_diff: float        # como en la tabla 5.3 (escala original)
    frobenius_scaled: float    # ‖D/mean(D) − M/mean(M)‖_F / n: comparable entre mapas
    spearman: float            # orden de las distancias conservado (1 = perfecto)


def conservation(x: np.ndarray, d_map: np.ndarray) -> MetricConservation:
    x = np.asarray(x, float)
    d_orig = np.sqrt(((x[:, None, :] - x[None]) ** 2).sum(-1))
    iu = np.triu_indices(x.shape[0], 1)
    a, b = d_orig[iu], d_map[iu]
    scaled = np.sqrt(((a / a.mean() - b / b.mean()) ** 2).sum() * 2) / x.shape[0]
    return MetricConservation(float(np.abs(a - b).sum() * 2), float(scaled),
                              float(spearmanr(a, b).correlation))


def thesis_report(model, x: np.ndarray, sample: int = 500, alpha: float = 0.5,
                  diagonals: bool = False, path: str = "shortest", centred: bool = False,
                  random_state: int | None = 0) -> dict:
    """Las dos medidas de la tesis para un modelo ajustado (BayesSOM u otro con
    ``weights_mean_``, ``coords_`` y ``predict``), sobre una muestra de puntos."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(random_state)
    idx = rng.choice(x.shape[0], min(sample, x.shape[0]), replace=False)
    xs = x[idx]
    w, c = model.weights_mean_, model.coords_
    win = model.predict(xs)
    img = conservation(xs, image_distance(w, c, win, alpha=alpha, centred=centred))
    gra = conservation(xs, graph_distance(w, c, win, diagonals=diagonals, path=path))
    return {"n_points": int(xs.shape[0]), "image": img.__dict__, "graph": gra.__dict__,
            "settings": {"alpha": alpha, "diagonals": diagonals, "path": path, "centred": centred}}
