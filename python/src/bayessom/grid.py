"""Map grid: node coordinates, distances and the correlation of the weight field.

These helpers are used by `bayessom.BayesSOM` and are public so that other models
can reuse the same geometry.
"""

from __future__ import annotations

import numpy as np

JITTER = 1e-6


def coordinates(rows: int, cols: int, topology: str = "rectangular") -> np.ndarray:
    """Coordinates of the nodes of a ``rows x cols`` map.

    Parameters
    ----------
    rows, cols : int
        Size of the map. Nodes are numbered row by row, ``k = r * cols + c``.
    topology : {"rectangular", "hexagonal"}, default="rectangular"
        In both topologies the immediate neighbours of a node are at distance 1. In the
        hexagonal grid odd rows are shifted by half a node.

    Returns
    -------
    ndarray of shape (rows * cols, 2)
        (row, column) position of each node in the plane.

    Raises
    ------
    ValueError
        If ``rows`` or ``cols`` is smaller than 1 or ``topology`` is unknown.

    Examples
    --------
    >>> coordinates(2, 2)
    array([[0., 0.],
           [0., 1.],
           [1., 0.],
           [1., 1.]])
    """
    if rows < 1 or cols < 1:
        raise ValueError("rows y cols deben ser >= 1")
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    r, c = r.ravel().astype(float), c.ravel().astype(float)
    if topology == "rectangular":
        return np.column_stack([r, c])
    if topology == "hexagonal":
        return np.column_stack([r * np.sqrt(3) / 2, c + 0.5 * (r % 2)])
    raise ValueError("topology debe ser 'rectangular' o 'hexagonal'")


def distances(coords: np.ndarray) -> np.ndarray:
    """Euclidean distances between all pairs of nodes.

    Parameters
    ----------
    coords : ndarray of shape (K, 2)
        Node coordinates, as returned by `coordinates`.

    Returns
    -------
    ndarray of shape (K, K)
        Symmetric matrix of distances in the plane of the map.
    """
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff**2).sum(-1))


def correlation(dist: np.ndarray, ell: float) -> np.ndarray:
    """Exponential correlation between nodes, ``C(ℓ)_kl = exp(-d_kl / ℓ)``.

    This is the prior correlation of the weight field: nodes closer than ``ell`` on the map
    have strongly correlated weights.

    Parameters
    ----------
    dist : ndarray of shape (K, K)
        Distances between nodes on the map.
    ell : float
        Neighbourhood scale, in units of the distance between neighbouring nodes.

    Returns
    -------
    ndarray of shape (K, K)
        Correlation matrix, with a small jitter (``1e-6``) added to the diagonal so that it
        is numerically positive definite.

    Raises
    ------
    ValueError
        If ``ell`` is not positive.
    """
    if ell <= 0:
        raise ValueError("ell debe ser > 0")
    return np.exp(-dist / ell) + JITTER * np.eye(dist.shape[0])


def neighbours(dist: np.ndarray) -> np.ndarray:
    """Boolean adjacency matrix of immediate neighbours.

    Parameters
    ----------
    dist : ndarray of shape (K, K)
        Distances between nodes on the map.

    Returns
    -------
    ndarray of bool, shape (K, K)
        ``True`` where two distinct nodes are at distance 1 (immediate neighbours in both
        topologies).
    """
    return (dist > 0) & (dist < 1.0 + 1e-9)


def default_ell_grid(rows: int, cols: int, m: int = 12) -> np.ndarray:
    """Default grid of neighbourhood scales on which ``ℓ`` is sampled.

    Parameters
    ----------
    rows, cols : int
        Size of the map.
    m : int, default=12
        Number of values.

    Returns
    -------
    ndarray of shape (m,)
        Geometrically spaced values from 0.5 to the longest side of the map.
    """
    return np.geomspace(0.5, max(rows, cols, 2), m)
