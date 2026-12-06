"""Rejilla del mapa: coordenadas, distancias y correlación del campo de pesos."""

from __future__ import annotations

import numpy as np

JITTER = 1e-6


def coordinates(rows: int, cols: int, topology: str = "rectangular") -> np.ndarray:
    """Coordenadas (K, 2) de los nodos. En la hexagonal, los vecinos están a distancia 1."""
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
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff**2).sum(-1))


def correlation(dist: np.ndarray, ell: float) -> np.ndarray:
    """C(ℓ)_kl = exp(-d_kl / ℓ) con un pequeño término en la diagonal."""
    if ell <= 0:
        raise ValueError("ell debe ser > 0")
    return np.exp(-dist / ell) + JITTER * np.eye(dist.shape[0])


def neighbours(dist: np.ndarray) -> np.ndarray:
    """Matriz booleana de vecinos inmediatos (distancia 1 en ambas topologías)."""
    return (dist > 0) & (dist < 1.0 + 1e-9)


def default_ell_grid(rows: int, cols: int, m: int = 12) -> np.ndarray:
    return np.geomspace(0.5, max(rows, cols, 2), m)
