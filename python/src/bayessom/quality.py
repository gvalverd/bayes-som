"""Metric preservation: how well a fitted map keeps the distances between points.

The quality of a map is measured by comparing two matrices of distances between points:
the Euclidean distances in the original space and the distances "through the map"
between their representatives. The functions work with any SOM, Bayesian or classical:
they only need the node weights, the node coordinates on the map and, depending on the
measure, the winning node or the soft membership of each point.

Distances through the map
-------------------------
- **Image distance** (`image_distance`): each point is seen as an image of the map
  whose intensity decays with the Manhattan distance to its winning node (1, 0.75, 0.5,
  0.25); the distance between two points is the weighted mean, over all pairs of nodes, of
  ``δ = α · map distance + (1 − α) · distance between weights``. From Utsugi (1997) as
  used in Valverde (2023), section 5.3.
- **Graph distance** (`graph_distance`): the map is a graph of immediate
  neighbours whose edges weigh the distance between the nodes' weights; the distance
  between two points is the shortest path between their winning nodes.
- **Membership images** (`bayesian_report`): with a Bayesian SOM the image of a point
  is its posterior membership, with no arbitrary intensity levels. Measures between images:
  expected cost (`expected_distance`), corrected image distance GD*
  (`energy_image_distance`), Wasserstein-1 (`wasserstein_distance`) and IMED
  (`imed_distance`). For a classical SOM the image is 0/1 at the winner, so both
  kinds of map are compared on equal terms.

`conservation` compares a distance matrix with the original one;
`thesis_report` and `bayesian_report` run all the measures on a fitted model.

Choices made where the original text is ambiguous (all configurable)
--------------------------------------------------------------------
1. The thesis cites Kruskal's algorithm for the shortest path. Kruskal builds the minimum
   spanning tree, not shortest paths. The default is the shortest path in the graph
   (Dijkstra); ``path="mst"`` uses the path inside Kruskal's tree.
2. The norm used to compare the two matrices is not fixed. `MetricConservation`
   reports the sum of absolute differences (original scale), the Frobenius norm of both
   matrices rescaled to mean 1, Spearman's correlation and Kruskal's stress-1 with optimal
   scaling.
3. The image distance is not a metric: ``d(x, x) > 0``. ``centred=True`` subtracts the mean
   of the two self-distances, which is 0 on the diagonal; `energy_image_distance` is
   the corrected version whose square root is a metric.
4. The table of weights of equation (10) has typos (0.565 and 0.2); the implemented values
   are the products of intensities (0.75² = 0.5625 and 0.5² = 0.25).

References
----------
A. Utsugi, "Hyperparameter selection for self-organizing maps", *Neural Computation*
9(3), 623-635 (1997).

G. Valverde Castilla, *Desarrollo de sistemas expertos con programación funcional y
metodología Big Data*, PhD thesis, Universidad Complutense de Madrid (2023).

L. Wang, Y. Zhang and J. Feng, "On the Euclidean distance of images", *IEEE Transactions
on Pattern Analysis and Machine Intelligence* 27(8), 1334-1339 (2005).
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
    """Image of each point: intensity of each node given the point's winning node.

    Parameters
    ----------
    coords : ndarray of shape (K, 2)
        Node coordinates (rectangular or hexagonal grid).
    winners : ndarray of int, shape (n,)
        Winning node of each point.
    levels : sequence of float, default=(1.0, 0.75, 0.5, 0.25)
        Intensity at Manhattan distance 0, 1, 2, ... from the winner. Nodes farther than the
        last level keep the last value.

    Returns
    -------
    ndarray of shape (n, K)
    """
    g = _grid_index(coords)
    manhattan = np.abs(g[winners][:, None, :] - g[None, :, :]).sum(-1)
    lv = np.asarray(levels, float)
    return lv[np.minimum(manhattan, len(lv) - 1)]


def delta_matrix(weights: np.ndarray, coords: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Cost between nodes used by the image distance, ``δ(k, l) = α d_D(k, l) + β GR(k, l)``.

    ``d_D`` is the Manhattan distance on the map divided by the side of the map and ``GR``
    the Euclidean distance between weights divided by its maximum (the "normalised
    Euclidean distance" of the thesis); ``β = 1 − α``.

    Parameters
    ----------
    weights : ndarray of shape (K, p)
        Node weights.
    coords : ndarray of shape (K, 2)
        Node coordinates.
    alpha : float, default=0.5
        Weight of the map distance, in [0, 1].

    Returns
    -------
    ndarray of shape (K, K)

    Raises
    ------
    ValueError
        If ``alpha`` is outside [0, 1].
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
    """Image distance between all pairs of points, ``GD = 2 / (K (K − 1)) · I Δ Iᵀ``.

    Parameters
    ----------
    weights : ndarray of shape (K, p)
    coords : ndarray of shape (K, 2)
    winners : ndarray of int, shape (n,)
        Winning node of each point.
    alpha : float, default=0.5
        See `delta_matrix`.
    centred : bool, default=False
        Subtract ``(d(x, x) + d(y, y)) / 2`` so that the diagonal is 0.
    levels : sequence of float, default=(1.0, 0.75, 0.5, 0.25)
        See `intensity`.

    Returns
    -------
    ndarray of shape (n, n)

    See Also
    --------
    energy_image_distance : corrected version (GD*) whose square root is a metric.
    """
    k = np.asarray(weights).shape[0]
    img = intensity(coords, winners, levels)
    d = 2.0 / (k * (k - 1)) * img @ delta_matrix(weights, coords, alpha) @ img.T
    if centred:
        diag = np.diag(d)
        d = d - (diag[:, None] + diag[None, :]) / 2
    return d


def node_graph(weights, coords, diagonals: bool = False) -> csr_matrix:
    """Graph of the map: edges between immediate neighbours, weighted by the distance between
    their weights.

    Parameters
    ----------
    weights : ndarray of shape (K, p)
    coords : ndarray of shape (K, 2)
    diagonals : bool, default=False
        Also connect diagonal neighbours (distance √2 on a rectangular grid).

    Returns
    -------
    scipy.sparse.csr_matrix of shape (K, K)
    """
    c = np.asarray(coords, float)
    d_grid = np.sqrt(((c[:, None, :] - c[None]) ** 2).sum(-1))
    limit = np.sqrt(2) + 1e-9 if diagonals else 1.0 + 1e-9
    adj = (d_grid > 0) & (d_grid <= limit)
    w = np.asarray(weights, float)
    d_w = np.sqrt(((w[:, None, :] - w[None]) ** 2).sum(-1))
    # un peso 0 se confundiría con "sin arista" en la matriz dispersa
    return csr_matrix(np.where(adj, np.maximum(d_w, 1e-12), 0.0))


def graph_distance(weights, coords, winners, diagonals: bool = False, path: str = "shortest") -> np.ndarray:
    """Graph distance between all pairs of points: length of the path between their winning
    nodes in `node_graph`.

    Parameters
    ----------
    weights : ndarray of shape (K, p)
    coords : ndarray of shape (K, 2)
    winners : ndarray of int, shape (n,)
    diagonals : bool, default=False
        See `node_graph`.
    path : {"shortest", "mst"}, default="shortest"
        Shortest path in the graph, or path inside its minimum spanning tree (Kruskal).

    Returns
    -------
    ndarray of shape (n, n)

    Raises
    ------
    ValueError
        If ``path`` is unknown.
    """
    g = node_graph(weights, coords, diagonals)
    if path == "mst":
        g = minimum_spanning_tree(g)
    elif path != "shortest":
        raise ValueError("path debe ser 'shortest' o 'mst'")
    sp = shortest_path(g, directed=False)
    return sp[np.ix_(winners, winners)]


@dataclass
class MetricConservation:
    """Comparison between the original distance matrix and a distance matrix through the map.

    Attributes
    ----------
    sum_abs_diff : float
        Sum of absolute differences over all ordered pairs, original scale (as in table 5.3
        of the thesis). Depends on the scale of the map distance.
    frobenius_scaled : float
        ``‖D/mean(D) − M/mean(M)‖_F / n``: comparable between maps. Lower is better.
    spearman : float
        Spearman correlation between the two sets of distances: 1 means the order of the
        distances is fully preserved.
    stress_scaled : float
        Kruskal's stress-1 after rescaling the map distances by the least-squares factor.
        Independent of the scale of the map distance. Lower is better.
    """
    sum_abs_diff: float        # como en la tabla 5.3 (escala original)
    frobenius_scaled: float    # ‖D/mean(D) − M/mean(M)‖_F / n: comparable entre mapas
    spearman: float            # orden de las distancias conservado (1 = perfecto)
    stress_scaled: float = float("nan")  # stress-1 con el mapa reescalado al mejor factor


def conservation(x: np.ndarray, d_map: np.ndarray) -> MetricConservation:
    """Compare the Euclidean distances between points with distances through the map.

    Parameters
    ----------
    x : ndarray of shape (n, p)
        Points, in the space where the original distances are measured.
    d_map : ndarray of shape (n, n)
        Distances between the same points through the map, for example from
        `image_distance` or `graph_distance`.

    Returns
    -------
    MetricConservation

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    >>> d = np.abs(x[:, None, 0] - x[None, :, 0])
    >>> round(conservation(x, d).spearman, 6)
    1.0
    """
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
    """The two measures of the thesis (image and graph distance) for a fitted model.

    Parameters
    ----------
    model : object
        Fitted map with ``weights_mean_``, ``coords_`` and ``predict`` (a `BayesSOM`
        or a wrapper around a classical SOM).
    x : ndarray of shape (n, p)
    sample : int, default=500
        Number of points sampled to build the n x n matrices.
    alpha : float, default=0.5
        See `delta_matrix`.
    diagonals : bool, default=False
        See `node_graph`.
    path : {"shortest", "mst"}, default="shortest"
        See `graph_distance`.
    centred : bool, default=False
        See `image_distance`.
    random_state : int or None, default=0
        Seed for the sample of points.

    Returns
    -------
    dict
        ``{"n_points", "image", "graph", "settings"}``, where ``image`` and ``graph`` hold
        the fields of `MetricConservation`.
    """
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
    """Image that is 1 at the winning node and 0 elsewhere, the image of a SOM without soft
    membership.

    Parameters
    ----------
    winners : ndarray of int, shape (n,)
    k : int
        Number of nodes.

    Returns
    -------
    ndarray of shape (n, k)
    """
    winners = np.asarray(winners, int)
    out = np.zeros((winners.size, k))
    out[np.arange(winners.size), winners] = 1.0
    return out


def membership_images(model, x: np.ndarray) -> np.ndarray:
    """Membership of each point to each node, used as its image.

    Uses ``model.predict_proba`` when the model has it; otherwise the 0/1 image of
    ``model.predict`` (see `hard_membership`).

    Parameters
    ----------
    model : object
        Fitted map with ``predict`` and ``weights_mean_``, and optionally ``predict_proba``.
    x : ndarray of shape (n, p)

    Returns
    -------
    ndarray of shape (n, K)
        Rows sum to 1.

    Raises
    ------
    ValueError
        If the rows are not probability distributions.
    """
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
    """Cost ``C(k, l)`` between nodes for the measures between images.

    Parameters
    ----------
    weights : ndarray of shape (K, p)
    coords : ndarray of shape (K, 2)
    cost : {"delta", "graph", "map", "grid"}, default="delta"
        ``"delta"``: the δ of the thesis (`delta_matrix`). ``"graph"``: shortest path in
        the map's graph, adding distances between weights. ``"map"``: Manhattan distance on the
        map divided by its side. ``"grid"``: Euclidean distance between node positions divided
        by the side; it does not use the weights (no circularity with the original space) and,
        being of strictly negative type, makes ``√GD*`` a metric between images.
    alpha : float, default=0.5
        Only for ``"delta"``.
    diagonals : bool, default=False
        Only for ``"graph"``.

    Returns
    -------
    ndarray of shape (K, K)

    Raises
    ------
    ValueError
        If ``cost`` is unknown.
    """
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
    """Expected cost between the nodes of two points, ``P C Pᵀ``.

    Each point's node is drawn from its image (membership), and the cost between the two
    nodes is averaged. As in the thesis, ``d(x, x) > 0`` unless the image is 0/1.

    Parameters
    ----------
    images : ndarray of shape (n, K)
    cost : ndarray of shape (K, K)
    centred : bool, default=False
        Subtract the mean of the two self-distances, so that the diagonal is 0.

    Returns
    -------
    ndarray of shape (n, n)
    """
    p = np.asarray(images, float)
    d = p @ np.asarray(cost, float) @ p.T
    return _centre(d) if centred else d


def energy_image_distance(images: np.ndarray, cost: np.ndarray, root: bool = True) -> np.ndarray:
    """Corrected image distance (GD*), built from differences of images.

    ``GD*(A, B) = −½ Σ_kl (A_k − B_k)(A_l − B_l) C(k, l)``, with each image normalised to sum
    1. It is the centred version of the image distance of the thesis and the energy distance
    between the two images seen as distributions over the nodes. ``GD*(A, A) = 0``; if the cost
    is of negative type (``node_cost(..., "delta")`` is), ``GD* ≥ 0`` and ``√GD*`` is a
    pseudometric, and a metric when the cost includes a Euclidean part between distinct
    weights or is ``node_cost(..., "grid")``.

    Works with the thesis image (`intensity`) and with Bayesian membership.

    Parameters
    ----------
    images : ndarray of shape (n, K)
        Non-negative images with positive total mass.
    cost : ndarray of shape (K, K)
    root : bool, default=True
        Return ``√GD*`` instead of ``GD*``.

    Returns
    -------
    ndarray of shape (n, n)

    Raises
    ------
    ValueError
        If an image has no mass.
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
    """Variant (b) of the thesis, ``Σ_kl (p_ik p_jk)(p_il p_jl) C(k, l)``.

    The thesis describes it as the product of four factors (each node seen from both images)
    but does not use it. It only weighs the region of the map that both images share, so it
    grows with the overlap and is 0 when they do not overlap: an experimental measure, not a
    metric.

    Parameters
    ----------
    images : ndarray of shape (n, K)
    cost : ndarray of shape (K, K)

    Returns
    -------
    ndarray of shape (n, n)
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
    """Wasserstein-1 distance between images with ground cost ``C``.

    By default, the Sinkhorn divergence ``S(a, b) = W_ε(a, b) − (W_ε(a, a) + W_ε(b, b)) / 2``
    with ``ε = reg · max(C)``: it approximates W-1, is 0 on the diagonal and is computed in
    batches. With 0/1 images it equals ``C(winner_i, winner_j)``.

    Parameters
    ----------
    images : ndarray of shape (n, K)
    cost : ndarray of shape (K, K)
    reg : float, default=0.02
        Entropic regularisation, relative to the largest cost.
    n_iter : int, default=300
        Sinkhorn iterations.
    exact : bool, default=False
        Solve each transport problem exactly by linear programming (slow; to validate on a
        few points).
    batch : int, default=2048
        Pairs processed at a time.

    Returns
    -------
    ndarray of shape (n, n)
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
    """IMage Euclidean Distance (IMED), ``sqrt((p_i − p_j)ᵀ G (p_i − p_j))``.

    Parameters
    ----------
    images : ndarray of shape (n, K)
    metric : ndarray of shape (K, K)
        Symmetric positive semidefinite matrix, for example
        `BayesSOM.node_correlation` or `grid_kernel`. With the identity it is the
        Euclidean distance between images.

    Returns
    -------
    ndarray of shape (n, n)
    """
    p = np.asarray(images, float)
    q = p @ np.asarray(metric, float) @ p.T
    d2 = np.diag(q)[:, None] + np.diag(q)[None, :] - 2 * q
    return np.sqrt(np.maximum(d2, 0.0))


def grid_kernel(coords: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Gaussian kernel between nodes, ``exp(−d² / 2σ²)``: the ``G`` of IMED for maps that do not
    estimate a node correlation.

    Parameters
    ----------
    coords : ndarray of shape (K, 2)
    sigma : float, default=1.0
        Bandwidth, in units of the distance between neighbouring nodes.

    Returns
    -------
    ndarray of shape (K, K)
    """
    c = np.asarray(coords, float)
    d2 = ((c[:, None, :] - c[None]) ** 2).sum(-1)
    return np.exp(-d2 / (2 * sigma ** 2))


def bayesian_report(model, x: np.ndarray, sample: int = 300, alpha: float = 0.5,
                    diagonals: bool = False, centred: bool = True, wasserstein: bool = True,
                    random_state: int | None = 0) -> dict:
    """Metric preservation measured with membership images, for any fitted map.

    Parameters
    ----------
    model : object
        Fitted map with ``weights_mean_``, ``coords_`` and ``predict``; ``predict_proba`` and
        ``node_correlation`` are used when available.
    x : ndarray of shape (n, p)
    sample : int, default=300
        Number of points sampled to build the n x n matrices.
    alpha : float, default=0.5
        See `delta_matrix`.
    diagonals : bool, default=False
        See `node_graph`.
    centred : bool, default=True
        Centre the image distances (see `expected_distance`).
    wasserstein : bool, default=True
        Include the Wasserstein distance, the slowest measure.
    random_state : int or None, default=0
        Seed for the sample of points.

    Returns
    -------
    dict
        One entry per measure, with the fields of `MetricConservation`:
        ``image_thesis`` (thesis image from the winner), ``image_membership`` and
        ``image_membership_joint`` (variants a and b), ``graph_expected``, ``imed`` and
        ``wasserstein``; plus ``settings``.

    Examples
    --------
    >>> from bayessom import quality
    >>> report = quality.bayesian_report(som, x, sample=200)  # doctest: +SKIP
    >>> report["imed"]["spearman"]  # doctest: +SKIP
    0.91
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
