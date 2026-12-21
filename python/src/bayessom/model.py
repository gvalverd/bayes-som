"""One-layer Bayesian self-organizing map (``spec/MODELO.md``, sections 2 to 4).

Model, for ``n`` points ``x_i`` in ``p`` dimensions and a map of ``K`` nodes::

    w_·j  ~ N(m_j 1_K, s_j² C(ℓ))        node weights of variable j, a Gaussian field
    π     ~ Dirichlet(a0 1_K)             mixing proportions
    z_i   ~ Categorical(π)                node of point i
    x_ij | z_i = k ~ N(w_kj, τ_j²)        observation
    τ_j² ~ InvGamma(a_tau, b_tau),  s_j² ~ InvGamma(a_s, b_s),  m_j ~ N(0, m_var)
    ℓ     ~ uniform on a grid of neighbourhood scales

with ``C(ℓ)_kl = exp(-d_kl / ℓ)`` and ``d_kl`` the distance between nodes on the map.
All full conditionals are conjugate, so the model is fitted by Gibbs sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp

from . import grid
from .stats import chunked_pass, log_membership, membership


@dataclass
class Priors:
    """Hyperparameters of the Bayesian SOM.

    The defaults are weakly informative on standardised data (``standardize=True``).

    Attributes
    ----------
    a0 : float, default=1.0
        Concentration of the symmetric Dirichlet prior on the node proportions.
    a_tau, b_tau : float, default=1.0
        Shape and scale of the inverse-gamma prior on the noise variances ``τ_j²``.
    a_s, b_s : float, default=2.0 and 1.0
        Shape and scale of the inverse-gamma prior on the field variances ``s_j²``.
    m_var : float, default=100.0
        Variance of the normal prior on the field means ``m_j``.

    Examples
    --------
    A prior that expects little noise around the prototypes:

    >>> Priors(a_tau=51.0, b_tau=0.5)  # doctest: +ELLIPSIS
    Priors(a0=1.0, a_tau=51.0, b_tau=0.5, ...)
    """

    a0: float = 1.0          # Dirichlet de las proporciones
    a_tau: float = 1.0       # InvGamma del ruido
    b_tau: float = 1.0
    a_s: float = 2.0         # InvGamma de la escala del campo
    b_s: float = 1.0
    m_var: float = 100.0     # varianza del prior de la media del campo


@dataclass
class Posterior:
    """Posterior draws kept after burn-in and thinning, on the standardised scale.

    Attributes
    ----------
    w : list of ndarray of shape (K, p)
        Node weights.
    tau2 : list of ndarray of shape (p,)
        Noise variances.
    log_pi : list of ndarray of shape (K,)
        Log node proportions.
    ell : list of float
        Neighbourhood scale.
    """

    w: list = field(default_factory=list)      # muestras (K, p) en escala estandarizada
    tau2: list = field(default_factory=list)   # (p,)
    log_pi: list = field(default_factory=list)  # (K,)
    ell: list = field(default_factory=list)    # escalares


class BayesSOM:
    """Bayesian self-organizing map fitted by Gibbs sampling.

    The node weights are a Gaussian random field on the map, so neighbouring nodes have
    similar weights because the prior correlates them. Each point belongs to every node
    with a posterior probability, and the neighbourhood scale ``ℓ`` is estimated.

    Parameters
    ----------
    rows, cols : int, default=10
        Size of the map (``K = rows * cols`` nodes).
    topology : {"rectangular", "hexagonal"}, default="rectangular"
        Layout of the nodes; see `bayessom.grid.coordinates`.
    n_iter : int, default=300
        Total Gibbs iterations.
    burn_in : int, default=150
        Iterations discarded before keeping draws. Must be smaller than ``n_iter``.
    thin : int, default=5
        Keep one draw every ``thin`` iterations after burn-in.
    ell_grid : array-like of float, optional
        Values on which the neighbourhood scale is sampled. Defaults to
        `bayessom.grid.default_ell_grid`.
    warmup_fixed_ell : int, default=30
        Initial iterations with ``ℓ`` fixed at its largest value, so that the map unfolds
        before the neighbourhood is allowed to shrink.
    priors : Priors, optional
        Hyperparameters; ``Priors()`` by default.
    standardize : bool, default=True
        Centre and scale each variable (with the sample weights) before fitting. Outputs
        such as ``weights_mean_`` are always returned on the original scale.
    unknown_quantile : float, default=0.01
        Quantile of the training log predictive density used as threshold by
        `unknown_profile`.
    random_state : int or None, default=0
        Seed of the random number generator.
    chunk : int, default=50_000
        Rows processed at a time in the data step, which bounds memory use.

    Attributes
    ----------
    weights_mean_ : ndarray of shape (K, p)
        Posterior mean of the node weights (prototypes), original scale.
    weights_sd_ : ndarray of shape (K, p)
        Posterior standard deviation of the node weights, original scale.
    ell_posterior_ : ndarray
        Kept draws of the neighbourhood scale.
    trace_ell_ : list of float
        ``ℓ`` at every iteration, to check convergence.
    posterior_ : Posterior
        All kept draws, standardised scale.
    coords_ : ndarray of shape (K, 2)
        Node coordinates on the map.
    dist_ : ndarray of shape (K, K)
        Distances between nodes on the map.
    unknown_threshold_ : float
        Log density below which a point is flagged by `unknown_profile`.
    mean_, std_ : ndarray of shape (p,)
        Centring and scaling used by ``standardize``.

    See Also
    --------
    TwoLayerBayesSOM : one map per stratum and a map of their prototypes.
    bayessom.quality : metric-preservation measures for fitted maps.

    Notes
    -----
    The only step that reads the data computes memberships and sufficient statistics
    (`bayessom.stats`); the others involve K x K matrices. The map is initialised on
    the plane of the first two principal components, which fixes its orientation and
    limits label switching to the symmetries of the grid.

    Examples
    --------
    >>> import numpy as np
    >>> from bayessom import BayesSOM
    >>> rng = np.random.default_rng(1)
    >>> x = np.vstack([rng.normal(c, 0.3, size=(60, 3)) for c in (-2, 0, 2)])
    >>> som = BayesSOM(rows=4, cols=4, n_iter=80, burn_in=40, warmup_fixed_ell=10)
    >>> som = som.fit(x)
    >>> som.weights_mean_.shape
    (16, 3)
    >>> bool(som.predict_proba(x[:5]).sum(1).round(6).all())
    True
    >>> som.unknown_profile(np.array([[10.0, 10.0, 10.0]]))
    array([ True])
    """

    def __init__(self, rows: int = 10, cols: int = 10, topology: str = "rectangular",
                 n_iter: int = 300, burn_in: int = 150, thin: int = 5,
                 ell_grid: np.ndarray | None = None, warmup_fixed_ell: int = 30,
                 priors: Priors | None = None, standardize: bool = True,
                 unknown_quantile: float = 0.01, random_state: int | None = 0,
                 chunk: int = 50_000):
        if burn_in >= n_iter:
            raise ValueError("burn_in must be smaller than n_iter")
        self.rows, self.cols, self.topology = rows, cols, topology
        self.n_iter, self.burn_in, self.thin = n_iter, burn_in, thin
        self.ell_grid = np.asarray(ell_grid if ell_grid is not None
                                   else grid.default_ell_grid(rows, cols))
        self.warmup_fixed_ell = warmup_fixed_ell
        self.priors = priors or Priors()
        self.standardize = standardize
        self.unknown_quantile = unknown_quantile
        self.random_state = random_state
        self.chunk = chunk

    # ------------------------------------------------------------------ utilidades
    def _scale(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def _init_plane(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Plano de las dos primeras componentes principales (inicialización clásica)."""
        mu = np.average(x, axis=0, weights=v)
        xc = x - mu
        cov = (xc * v[:, None]).T @ xc / v.sum()
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vals, vecs = np.clip(vals[order], 0, None), vecs[:, order]
        c = self.coords_
        span = np.ptp(c, axis=0)
        span[span == 0] = 1.0
        u = 2 * (c - c.min(0)) / span - 1          # coordenadas del mapa en [-1, 1]
        w = np.tile(mu, (c.shape[0], 1))
        for d in range(min(2, x.shape[1])):
            w += u[:, d:d + 1] * np.sqrt(vals[d]) * vecs[:, d][None, :]
        return w

    # ------------------------------------------------------------------ ajuste
    def fit(self, x: np.ndarray, sample_weight: np.ndarray | None = None) -> BayesSOM:
        """Fit the map by Gibbs sampling.

        Parameters
        ----------
        x : array-like of shape (n, p)
            Data, with ``n >= 2``.
        sample_weight : array-like of shape (n,), optional
            Positive weight of each point (for example, survey weights or the size of the
            group a point stands for). Defaults to 1.

        Returns
        -------
        BayesSOM
            The fitted model (``self``).

        Raises
        ------
        ValueError
            If ``x`` is not a 2-D array with at least two rows, or the weights are not
            positive and of length ``n``.
        """
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("x must be a 2-D array (n, p) with n >= 2")
        v = np.ones(x.shape[0]) if sample_weight is None else np.asarray(sample_weight, float)
        if v.shape != (x.shape[0],) or np.any(v <= 0):
            raise ValueError("sample_weight must be positive and of length n")
        rng = np.random.default_rng(self.random_state)
        if self.standardize:
            self.mean_ = np.average(x, axis=0, weights=v)
            sd = np.sqrt(np.average((x - self.mean_) ** 2, axis=0, weights=v))
            self.std_ = np.where(sd > 0, sd, 1.0)
        else:
            self.mean_, self.std_ = np.zeros(x.shape[1]), np.ones(x.shape[1])
        xs = self._scale(x)
        n_obs, p = xs.shape
        pr = self.priors

        self.coords_ = grid.coordinates(self.rows, self.cols, self.topology)
        self.dist_ = grid.distances(self.coords_)
        k = self.coords_.shape[0]
        # factorizaciones de C(ℓ) para toda la rejilla de ℓ (se calculan una vez)
        chol = [np.linalg.cholesky(grid.correlation(self.dist_, e)) for e in self.ell_grid]
        cinv = [cho_solve((lc, True), np.eye(k)) for lc in chol]
        logdet = np.array([2 * np.log(np.diag(lc)).sum() for lc in chol])
        ones = np.ones(k)

        w = self._init_plane(xs, v)
        tau2 = np.ones(p)
        s2 = np.ones(p)
        m = np.zeros(p)
        log_pi = np.full(k, -np.log(k))
        ell_idx = len(self.ell_grid) - 1
        post = Posterior()
        self.trace_ell_ = []

        for it in range(self.n_iter):
            # 1-2. pertenencia y estadísticos suficientes (lo único que recorre los datos)
            n_k, s_kj, q_j = chunked_pass(xs, v, w, tau2, log_pi, rng, self.chunk)
            n_tot = n_k.sum()
            # 3. proporciones
            log_pi = np.log(np.clip(rng.dirichlet(pr.a0 + n_k), 1e-300, None))
            # 4. pesos, conjugado por dimensión
            ci = cinv[ell_idx]
            for j in range(p):
                prec = ci / s2[j] + np.diag(n_k / tau2[j])
                c_prec = cho_factor(prec, lower=True)
                rhs = ci @ (m[j] * ones) / s2[j] + s_kj[:, j] / tau2[j]
                mean = cho_solve(c_prec, rhs)
                eps = rng.standard_normal(k)
                w[:, j] = mean + solve_triangular(c_prec[0], eps, lower=True, trans="T")
            # 5. ruido
            tau2 = 1.0 / rng.gamma(pr.a_tau + n_tot / 2, 1.0 / (pr.b_tau + q_j / 2))
            # 6-7. escala y media del campo
            for j in range(p):
                r = w[:, j] - m[j]
                s2[j] = 1.0 / rng.gamma(pr.a_s + k / 2, 1.0 / (pr.b_s + r @ ci @ r / 2))
                prec_m = 1.0 / pr.m_var + ones @ ci @ ones / s2[j]
                mean_m = (ones @ ci @ w[:, j] / s2[j]) / prec_m
                m[j] = mean_m + rng.standard_normal() / np.sqrt(prec_m)
            # 8. escala de vecindad (Gibbs sobre la rejilla), tras el calentamiento
            if it >= self.warmup_fixed_ell:
                lp = np.zeros(len(self.ell_grid))
                for g in range(len(self.ell_grid)):
                    for j in range(p):
                        r = w[:, j] - m[j]
                        lp[g] += -0.5 * (k * np.log(s2[j]) + logdet[g]) - 0.5 * r @ cinv[g] @ r / s2[j]
                probs = np.exp(lp - logsumexp(lp))
                ell_idx = int(rng.choice(len(self.ell_grid), p=probs))
            self.trace_ell_.append(float(self.ell_grid[ell_idx]))
            if it >= self.burn_in and (it - self.burn_in) % self.thin == 0:
                post.w.append(w.copy())
                post.tau2.append(tau2.copy())
                post.log_pi.append(log_pi.copy())
                post.ell.append(float(self.ell_grid[ell_idx]))

        self.posterior_ = post
        ws = np.stack(post.w)
        self.weights_mean_ = ws.mean(0) * self.std_ + self.mean_     # escala original
        self.weights_sd_ = ws.std(0) * self.std_
        self.ell_posterior_ = np.array(post.ell)
        sample = xs if n_obs <= 50_000 else xs[rng.choice(n_obs, 50_000, replace=False)]
        self.unknown_threshold_ = float(np.quantile(self._log_predictive_scaled(sample),
                                                    self.unknown_quantile))
        return self

    # ------------------------------------------------------------------ inferencia
    def _log_predictive_scaled(self, xs: np.ndarray) -> np.ndarray:
        post = self.posterior_
        lps = np.stack([logsumexp(log_membership(xs, w, t, lp), axis=1)
                        for w, t, lp in zip(post.w, post.tau2, post.log_pi, strict=True)])
        jac = -np.log(self.std_).sum()       # densidad en la escala original
        return logsumexp(lps, axis=0) - np.log(lps.shape[0]) + jac

    def log_predictive(self, x: np.ndarray) -> np.ndarray:
        """Log posterior predictive density of new points.

        ``log p(x | data)``, averaging the mixture density over the posterior draws, on the
        scale of the original data.

        Parameters
        ----------
        x : array-like of shape (m, p)

        Returns
        -------
        ndarray of shape (m,)
        """
        return self._log_predictive_scaled(self._scale(np.asarray(x, float)))

    def unknown_profile(self, x: np.ndarray) -> np.ndarray:
        """Flag points that the map has not seen.

        A point is flagged when its log predictive density is below
        ``unknown_threshold_``, the ``unknown_quantile`` of the training points.

        Parameters
        ----------
        x : array-like of shape (m, p)

        Returns
        -------
        ndarray of bool, shape (m,)
        """
        return self.log_predictive(x) < self.unknown_threshold_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Soft membership of each point to each node.

        Posterior mean, over the kept draws, of ``P(z = k | x)``.

        Parameters
        ----------
        x : array-like of shape (m, p)

        Returns
        -------
        ndarray of shape (m, K)
            Rows sum to 1.
        """
        xs = self._scale(np.asarray(x, float))
        post = self.posterior_
        return np.mean([membership(xs, w, t, lp)
                        for w, t, lp in zip(post.w, post.tau2, post.log_pi, strict=True)], axis=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Most probable node of each point.

        Parameters
        ----------
        x : array-like of shape (m, p)

        Returns
        -------
        ndarray of int, shape (m,)
            Node index ``k = row * cols + col``.
        """
        return self.predict_proba(x).argmax(1)

    def node_correlation(self) -> np.ndarray:
        """Estimated correlation between nodes, ``C(ℓ̂)``.

        ``ℓ̂`` is the posterior median of the neighbourhood scale. The matrix can be used
        directly as the prior covariance (up to a scale) of segment-level effects in a
        hierarchical model, so that sparse segments borrow strength from similar ones.

        Returns
        -------
        ndarray of shape (K, K)
        """
        return grid.correlation(self.dist_, float(np.median(self.ell_posterior_)))

    # ------------------------------------------------------------------ calidad del mapa
    def quantization_error(self, x: np.ndarray) -> float:
        """Mean Euclidean distance from each point to its closest prototype.

        Parameters
        ----------
        x : array-like of shape (m, p)

        Returns
        -------
        float
        """
        x = np.asarray(x, float)
        d = np.sqrt(((x[:, None, :] - self.weights_mean_[None]) ** 2).sum(-1))
        return float(d.min(1).mean())

    def topographic_error(self, x: np.ndarray) -> float:
        """Kohonen's topographic error.

        Share of points whose two closest prototypes are not immediate neighbours on the
        map.

        Parameters
        ----------
        x : array-like of shape (m, p)

        Returns
        -------
        float
            Between 0 (perfect) and 1.
        """
        x = np.asarray(x, float)
        d = ((x[:, None, :] - self.weights_mean_[None]) ** 2).sum(-1)
        best2 = np.argsort(d, axis=1)[:, :2]
        adj = grid.neighbours(self.dist_)
        return float(1.0 - adj[best2[:, 0], best2[:, 1]].mean())

    def topology_preservation(self) -> float:
        """Spearman correlation between map distances and prototype distances.

        Kohonen's topographic error penalises two distant nodes that represent the same
        group, which the Bayesian model allows. This measure compares the global order of
        the map instead, and is the quality criterion used in the tests.

        Returns
        -------
        float
            1 when the order of distances on the map matches that of the prototypes.
        """
        from scipy.stats import spearmanr

        w = self.weights_mean_
        iu = np.triu_indices(w.shape[0], 1)
        proto = np.sqrt(((w[:, None, :] - w[None]) ** 2).sum(-1))
        return float(spearmanr(self.dist_[iu], proto[iu]).correlation)

    def u_matrix(self) -> np.ndarray:
        """Unified distance matrix (U-matrix) of the fitted map.

        Mean distance from each prototype to those of its immediate neighbours. High values
        mark boundaries between groups.

        Returns
        -------
        ndarray of shape (rows, cols)
        """
        adj = grid.neighbours(self.dist_)
        w = self.weights_mean_
        out = np.zeros(w.shape[0])
        for k in range(w.shape[0]):
            nb = np.where(adj[k])[0]
            out[k] = np.linalg.norm(w[nb] - w[k], axis=1).mean() if nb.size else 0.0
        return out.reshape(self.rows, self.cols)
