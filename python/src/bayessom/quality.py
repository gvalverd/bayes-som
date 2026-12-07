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
    stress_scaled: float = float("nan")  # stress-1 con el mapa reescalado al mejor factor


def conservation(x: np.ndarray, d_map: np.ndarray) -> MetricConservation:
    x = np.asarray(x, float)
    d_orig = np.sqrt(((x[:, None, :] - x[None]) ** 2).sum(-1))
    iu = np.triu_indices(x.shape[0], 1)
    a, b = d_orig[iu], d_map[iu]
    scaled = np.sqrt(((a / a.mean() - b / b.mean()) ** 2).sum() * 2) / x.shape[0]
    # stress-1 de Kruskal con escala óptima: s = argmin Σ(a − s·b)², stress = √(Σ(a − s·b)² / Σa²).
    # No depende de la escala de la distancia del mapa (la de imagen de la tesis es ~7 veces
    # menor que la original, y su suma de diferencias mide sobre todo esa diferencia de escala).
    s_opt = (a @ b) / (b @ b) if b @ b > 0 else 0.0
    stress = np.sqrt(((a - s_opt * b) ** 2).sum() / (a @ a))
    return MetricConservation(float(np.abs(a - b).sum() * 2), float(scaled),
                              float(spearmanr(a, b).correlation), float(stress))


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


# ---------------------------------------------------------------------------------------
# Imagen bayesiana (v0.3): la imagen de cada punto es su pertenencia a posteriori
# ---------------------------------------------------------------------------------------
#
# En la tesis, la imagen de un punto se construye desde su nodo ganador con intensidades
# fijas (1, 0,75, 0,5, 0,25). El SOM bayesiano da directamente la probabilidad de que el
# punto pertenezca a cada nodo: esa matriz R x C es su imagen natural, sin niveles
# arbitrarios y con la incertidumbre del modelo (un punto entre dos zonas del mapa tiene
# dos manchas). Para un SOM clásico, sin pertenencia, la imagen es 0/1 en el ganador y
# todas las medidas se reducen a la distancia entre ganadores, así que los dos tipos de
# mapa se comparan con la misma vara.
#
# Medidas entre las imágenes p_i, p_j (vectores de K probabilidades) y un coste C(k, l)
# entre nodos (δ de la tesis, camino mínimo en el grafo o distancia en el mapa):
#
# - distancia de imagen, variante (a) de la tesis con la pertenencia como intensidad:
#   Σ_kl p_ik p_jl C(k, l), el coste esperado entre los nodos de los dos puntos;
# - variante (b) de la tesis ("probabilidad conjunta", producto de cuatro factores):
#   Σ_kl (p_ik p_jk)(p_il p_jl) C(k, l);
# - Wasserstein-1 con coste C: el menor coste de transportar una imagen sobre la otra
#   (divergencia de Sinkhorn, que vale 0 entre una imagen y ella misma);
# - IMED (Wang, Zhang y Feng, 2005): sqrt((p_i − p_j)ᵀ G (p_i − p_j)) con G la
#   correlación entre nodos C(ℓ̂) estimada por el propio modelo.


def hard_membership(winners: np.ndarray, k: int) -> np.ndarray:
    """Imagen 0/1 en el nodo ganador, (n, K): la de un SOM sin pertenencia blanda."""
    winners = np.asarray(winners, int)
    out = np.zeros((winners.size, k))
    out[np.arange(winners.size), winners] = 1.0
    return out


def membership_images(model, x: np.ndarray) -> np.ndarray:
    """Pertenencia de cada punto a cada nodo, (n, K): ``predict_proba`` si el modelo la
    tiene; si no, la imagen 0/1 de ``predict``."""
    x = np.asarray(x, float)
    if hasattr(model, "predict_proba"):
        p = np.asarray(model.predict_proba(x), float)
    else:
        p = hard_membership(model.predict(x), np.asarray(model.weights_mean_).shape[0])
    if np.any(p < -1e-12) or not np.allclose(p.sum(1), 1.0, atol=1e-6):
        raise ValueError("cada imagen debe ser una distribución de probabilidad sobre los nodos")
    return np.clip(p, 0.0, None)


def node_cost(weights, coords, cost: str = "delta", alpha: float = 0.5,
              diagonals: bool = False) -> np.ndarray:
    """Coste C(k, l) entre nodos: ``delta`` (el δ de la tesis), ``graph`` (camino mínimo
    en el grafo del mapa, sumando distancias entre pesos), ``map`` (Manhattan / lado) o
    ``grid`` (euclídea entre las posiciones de los nodos / lado).

    ``grid`` no usa los pesos (β = 0, sin circularidad con el espacio original) y, por ser
    euclídea entre puntos distintos, es de tipo negativo estricto: con ella √GD* es una
    métrica entre imágenes. Manhattan sola no lo es en general."""
    if cost == "delta":
        return delta_matrix(weights, coords, alpha)
    if cost == "graph":
        return shortest_path(node_graph(weights, coords, diagonals), directed=False)
    if cost == "map":
        g = _grid_index(coords)
        return np.abs(g[:, None, :] - g[None, :, :]).sum(-1) / (int(g.max(0).max()) + 1)
    if cost == "grid":
        c = np.asarray(coords, float)
        side = int(_grid_index(coords).max(0).max()) + 1
        return np.sqrt(((c[:, None, :] - c[None]) ** 2).sum(-1)) / side
    raise ValueError("cost debe ser 'delta', 'graph', 'map' o 'grid'")


def _centre(d: np.ndarray) -> np.ndarray:
    diag = np.diag(d).copy()
    return d - (diag[:, None] + diag[None, :]) / 2


def expected_distance(images: np.ndarray, cost: np.ndarray, centred: bool = False) -> np.ndarray:
    """Variante (a) con la pertenencia como intensidad: P C Pᵀ, (n, n).

    Es el coste esperado entre el nodo de un punto y el del otro si cada uno se sortea con
    su pertenencia. Como en la tesis, d(x, x) > 0 salvo que la imagen sea 0/1;
    ``centred=True`` resta la media de los términos propios.
    """
    p = np.asarray(images, float)
    d = p @ np.asarray(cost, float) @ p.T
    return _centre(d) if centred else d


def energy_image_distance(images: np.ndarray, cost: np.ndarray, root: bool = True) -> np.ndarray:
    """Distancia de imagen corregida (GD*): diferencias de imágenes en lugar de imágenes.

    GD*(A, B) = −½ Σₖₗ (Aₖ − Bₖ)(Aₗ − Bₗ) C(k, l), con cada imagen normalizada a suma 1.
    Es la versión centrada de la distancia de imagen de la tesis y la distancia de energía
    entre las dos imágenes vistas como distribuciones sobre los nodos. GD*(A, A) = 0 y, si
    el coste es de tipo negativo (``node_cost(..., "delta")`` lo es: Manhattan en el mapa y
    euclídea entre pesos), GD* ≥ 0 y √GD* es una pseudodistancia; con una parte euclídea
    entre pesos distintos (β > 0), una métrica entre imágenes.

    Sirve con la imagen de la tesis (``intensity``) y con la pertenencia bayesiana.
    ``root=True`` devuelve √GD*.
    """
    p = np.asarray(images, float)
    s = p.sum(1, keepdims=True)
    if np.any(s <= 0):
        raise ValueError("cada imagen debe tener masa positiva")
    p = p / s
    d = np.clip(_centre(p @ np.asarray(cost, float) @ p.T), 0.0, None)   # redondeo
    np.fill_diagonal(d, 0.0)
    return np.sqrt(d) if root else d


def joint_image_distance(images: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Variante (b) de la tesis: Σ_kl (p_ik p_jk)(p_il p_jl) C(k, l), (n, n).

    La tesis la describe como el producto de cuatro factores (cada nodo visto desde las dos
    imágenes) pero no la aplica. Pondera solo la zona del mapa que las dos imágenes
    comparten, de modo que crece con el solapamiento y es 0 si no se solapan: se informa
    como medida experimental, no como métrica.
    """
    p = np.asarray(images, float)
    c = np.asarray(cost, float)
    outer = np.einsum("ik,il->ikl", p, p).reshape(p.shape[0], -1)
    return (outer * c.reshape(1, -1)) @ outer.T


def _sinkhorn_cost(a: np.ndarray, b: np.ndarray, kern: np.ndarray, kc: np.ndarray,
                   n_iter: int) -> np.ndarray:
    """Coste de transporte del plan de Sinkhorn para lotes de pares (filas de a y b)."""
    tiny = 1e-300
    u = np.ones_like(a)
    v = np.ones_like(b)
    for _ in range(n_iter):
        u = a / np.maximum(v @ kern.T, tiny)
        v = b / np.maximum(u @ kern, tiny)
    return np.einsum("bk,bk->b", u, v @ kc.T)


def _exact_w1(a: np.ndarray, b: np.ndarray, cost: np.ndarray) -> float:
    from scipy.optimize import linprog

    k = cost.shape[0]
    eq = np.vstack([np.kron(np.eye(k), np.ones(k)), np.kron(np.ones(k), np.eye(k))])
    res = linprog(cost.ravel(), A_eq=eq, b_eq=np.concatenate([a, b]), bounds=(0, None),
                  method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.fun)


def wasserstein_distance(images: np.ndarray, cost: np.ndarray, reg: float = 0.02,
                         n_iter: int = 300, exact: bool = False, batch: int = 2048) -> np.ndarray:
    """Wasserstein-1 entre imágenes con coste C, (n, n).

    Por defecto, divergencia de Sinkhorn S(a, b) = W_ε(a, b) − (W_ε(a, a) + W_ε(b, b)) / 2,
    con ε = reg · max(C): aproxima W-1, vale 0 en la diagonal y se calcula por lotes.
    Con imágenes 0/1 da exactamente C(ganador_i, ganador_j). ``exact=True`` resuelve el
    problema de transporte por programación lineal (lento; para validar con pocos puntos).
    """
    p = np.asarray(images, float)
    c = np.asarray(cost, float)
    n = p.shape[0]
    out = np.zeros((n, n))
    iu, ju = np.triu_indices(n, 1)
    if exact:
        for i, j in zip(iu, ju, strict=True):
            out[i, j] = out[j, i] = _exact_w1(p[i], p[j], c)
        return out
    eps = reg * (c.max() if c.max() > 0 else 1.0)
    kern = np.exp(-c / eps)
    kc = kern * c
    self_cost = np.concatenate([_sinkhorn_cost(p[s:s + batch], p[s:s + batch], kern, kc, n_iter)
                                for s in range(0, n, batch)])
    for s in range(0, iu.size, batch):
        i, j = iu[s:s + batch], ju[s:s + batch]
        w = _sinkhorn_cost(p[i], p[j], kern, kc, n_iter) - (self_cost[i] + self_cost[j]) / 2
        out[i, j] = out[j, i] = np.maximum(w, 0.0)
    return out


def imed_distance(images: np.ndarray, metric: np.ndarray) -> np.ndarray:
    """IMED: sqrt((p_i − p_j)ᵀ G (p_i − p_j)), (n, n), con G simétrica semidefinida positiva
    (por ejemplo ``BayesSOM.node_correlation()``). Con G = I es la euclídea entre imágenes."""
    p = np.asarray(images, float)
    q = p @ np.asarray(metric, float) @ p.T
    d2 = np.diag(q)[:, None] + np.diag(q)[None, :] - 2 * q
    return np.sqrt(np.maximum(d2, 0.0))


def grid_kernel(coords: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Núcleo gaussiano entre nodos, exp(−d² / 2σ²): la G de IMED para mapas sin C(ℓ̂)."""
    c = np.asarray(coords, float)
    d2 = ((c[:, None, :] - c[None]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def bayesian_report(model, x: np.ndarray, sample: int = 300, alpha: float = 0.5,
                    diagonals: bool = False, centred: bool = True, wasserstein: bool = True,
                    random_state: int | None = 0) -> dict:
    """Conservación del espacio métrico con las imágenes de pertenencia, para cualquier
    modelo con ``weights_mean_``, ``coords_`` y ``predict`` (y ``predict_proba`` si lo tiene).

    Devuelve, para cada medida, la comparación con la matriz de distancias originales
    (``conservation``): la imagen de la tesis desde el ganador, la imagen de pertenencia en
    sus variantes (a) y (b), el grafo esperado, Wasserstein con el δ de la tesis e IMED
    (con ``node_correlation()`` si el modelo la tiene; si no, un núcleo gaussiano).
    """
    x = np.asarray(x, float)
    rng = np.random.default_rng(random_state)
    xs = x[rng.choice(x.shape[0], min(sample, x.shape[0]), replace=False)]
    w, c = np.asarray(model.weights_mean_, float), model.coords_
    img = membership_images(model, xs)
    delta = node_cost(w, c, "delta", alpha)
    graph = node_cost(w, c, "graph", diagonals=diagonals)
    g = model.node_correlation() if hasattr(model, "node_correlation") else grid_kernel(c)
    maps = {
        "image_thesis": image_distance(w, c, img.argmax(1), alpha=alpha, centred=centred),
        "image_membership": expected_distance(img, delta, centred=centred),
        "image_membership_joint": joint_image_distance(img, delta),
        "graph_expected": expected_distance(img, graph, centred=centred),
        "imed": imed_distance(img, g),
    }
    if wasserstein:
        maps["wasserstein"] = wasserstein_distance(img, delta)
    out = {name: conservation(xs, d).__dict__ for name, d in maps.items()}
    out["settings"] = {"n_points": int(xs.shape[0]), "alpha": alpha, "diagonals": diagonals,
                       "centred": centred, "soft_membership": hasattr(model, "predict_proba")}
    return out
