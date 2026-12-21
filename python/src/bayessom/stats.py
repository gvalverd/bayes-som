"""Steps of the Gibbs sampler that touch the data: memberships and sufficient statistics.

They are the only steps whose cost grows with the number of points. The Spark version
(``scala/``) implements exactly these functions as a map over partitions followed by a
reduce; the rest of the sampler only involves K x K matrices.

Notation: ``n`` points, ``p`` variables, ``K`` nodes; ``w`` (K, p) node weights, ``tau2``
(p,) noise variances shared by all nodes, ``log_pi`` (K,) log mixing proportions.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def log_membership(x: np.ndarray, w: np.ndarray, tau2: np.ndarray, log_pi: np.ndarray) -> np.ndarray:
    """Unnormalised log posterior membership, ``log P(z_i = k | x_i) + const``.

    Each node is a Gaussian with mean ``w[k]`` and diagonal covariance ``diag(tau2)``.

    Parameters
    ----------
    x : ndarray of shape (n, p)
    w : ndarray of shape (K, p)
    tau2 : ndarray of shape (p,)
    log_pi : ndarray of shape (K,)

    Returns
    -------
    ndarray of shape (n, K)
        ``log pi_k + log N(x_i | w_k, diag(tau2))``.
    """
    inv = 1.0 / tau2
    a = (x**2) @ inv
    b = x @ (w * inv).T
    c = ((w**2) * inv).sum(1)
    const = -0.5 * np.log(2 * np.pi * tau2).sum()
    return log_pi[None, :] - 0.5 * (a[:, None] - 2 * b + c[None, :]) + const


def membership(x, w, tau2, log_pi) -> np.ndarray:
    """Posterior membership probabilities of each point to each node.

    Parameters
    ----------
    x, w, tau2, log_pi
        As in `log_membership`.

    Returns
    -------
    ndarray of shape (n, K)
        Rows sum to 1.
    """
    lp = log_membership(x, w, tau2, log_pi)
    return np.exp(lp - logsumexp(lp, axis=1, keepdims=True))


def sample_assignments(prob: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one node per point from its membership probabilities.

    Parameters
    ----------
    prob : ndarray of shape (n, K)
        Rows must sum to 1.
    rng : numpy.random.Generator

    Returns
    -------
    ndarray of int, shape (n,)
        Sampled node of each point.
    """
    u = rng.random(prob.shape[0])[:, None]
    return np.minimum((np.cumsum(prob, axis=1) < u).sum(1), prob.shape[1] - 1)


def sufficient_stats(x: np.ndarray, z: np.ndarray, v: np.ndarray, w: np.ndarray, k: int):
    """Weighted sufficient statistics of the current assignment.

    Parameters
    ----------
    x : ndarray of shape (n, p)
    z : ndarray of int, shape (n,)
        Node of each point.
    v : ndarray of shape (n,)
        Sample weights.
    w : ndarray of shape (K, p)
        Current node weights.
    k : int
        Number of nodes.

    Returns
    -------
    n : ndarray of shape (K,)
        Weighted count per node, ``n_k = Σ_i v_i [z_i = k]``.
    s : ndarray of shape (K, p)
        Weighted sums, ``S_kj = Σ_i v_i x_ij [z_i = k]``.
    q : ndarray of shape (p,)
        Weighted squared residuals, ``Q_j = Σ_i v_i (x_ij - w_{z_i j})²``.
    """
    n = np.bincount(z, weights=v, minlength=k)
    s = np.zeros((k, x.shape[1]))
    np.add.at(s, z, x * v[:, None])
    q = (v[:, None] * (x - w[z]) ** 2).sum(0)
    return n, s, q


def chunked_pass(x, v, w, tau2, log_pi, rng, chunk: int = 50_000):
    """Steps 1 and 2 of the Gibbs sampler, processed in chunks of rows.

    Samples an assignment for every point and accumulates the sufficient statistics, so
    that memory use does not grow with ``n``.

    Parameters
    ----------
    x : ndarray of shape (n, p)
    v : ndarray of shape (n,)
        Sample weights.
    w, tau2, log_pi
        Current parameters, as in `log_membership`.
    rng : numpy.random.Generator
    chunk : int, default=50_000
        Rows per chunk.

    Returns
    -------
    tuple of ndarray
        ``(n, S, Q)`` summed over all chunks; see `sufficient_stats`.
    """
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
