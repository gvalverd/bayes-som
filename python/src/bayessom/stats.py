"""Pasos que recorren los datos: pertenencia y estadísticos suficientes.

Son los únicos que dependen de n. La versión Spark (scala/) implementa exactamente
estas dos funciones como map por partición y reduce; el resto del Gibbs es igual.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def log_membership(x: np.ndarray, w: np.ndarray, tau2: np.ndarray, log_pi: np.ndarray) -> np.ndarray:
    """log P(z_i = k | x_i) sin normalizar, (n, K). Gaussianas diagonales comunes a los nodos."""
    inv = 1.0 / tau2
    a = (x**2) @ inv
    b = x @ (w * inv).T
    c = ((w**2) * inv).sum(1)
    const = -0.5 * np.log(2 * np.pi * tau2).sum()
    return log_pi[None, :] - 0.5 * (a[:, None] - 2 * b + c[None, :]) + const


def membership(x, w, tau2, log_pi) -> np.ndarray:
    lp = log_membership(x, w, tau2, log_pi)
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


def sample_assignments(prob: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(prob.shape[0])[:, None]
    return np.minimum((np.cumsum(prob, axis=1) < u).sum(1), prob.shape[1] - 1)


def sufficient_stats(x: np.ndarray, z: np.ndarray, v: np.ndarray, w: np.ndarray, k: int):
    """n_k = Σ v [z=k];  S_kj = Σ v x_ij [z=k];  Q_j = Σ v (x_ij - w_{z_i j})²."""
    n = np.bincount(z, weights=v, minlength=k)
    s = np.zeros((k, x.shape[1]))
    np.add.at(s, z, x * v[:, None])
    q = (v[:, None] * (x - w[z]) ** 2).sum(0)
    return n, s, q


def chunked_pass(x, v, w, tau2, log_pi, rng, chunk: int = 50_000):
    """Pasos 1 y 2 del Gibbs por bloques: devuelve (n, S, Q) acumulados."""
    k, p = w.shape
    n_tot, s_tot, q_tot = np.zeros(k), np.zeros((k, p)), np.zeros(p)
    for start in range(0, x.shape[0], chunk):
        xs, vs = x[start:start + chunk], v[start:start + chunk]
        z = sample_assignments(membership(xs, w, tau2, log_pi), rng)
        n, s, q = sufficient_stats(xs, z, vs, w, k)
        n_tot += n
        s_tot += s
        q_tot += q
    return n_tot, s_tot, q_tot
