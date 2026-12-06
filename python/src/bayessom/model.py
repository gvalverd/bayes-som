"""SOM bayesiano de una capa (spec/MODELO.md, secciones 2 a 4)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp

from . import grid
from .stats import chunked_pass, log_membership, membership


@dataclass
class Priors:
    a0: float = 1.0          # Dirichlet de las proporciones
    a_tau: float = 1.0       # InvGamma del ruido
    b_tau: float = 1.0
    a_s: float = 2.0         # InvGamma de la escala del campo
    b_s: float = 1.0
    m_var: float = 100.0     # varianza del prior de la media del campo


@dataclass
class Posterior:
    w: list = field(default_factory=list)      # muestras (K, p) en escala estandarizada
    tau2: list = field(default_factory=list)   # (p,)
    log_pi: list = field(default_factory=list)  # (K,)
    ell: list = field(default_factory=list)    # escalares


class BayesSOM:
    """SOM bayesiano: pesos como campo gaussiano sobre el mapa y pertenencia blanda.

    Parámetros principales: tamaño del mapa (rows, cols), topología, iteraciones de Gibbs
    (n_iter, burn_in, thin), rejilla de escalas de vecindad (ell_grid) e iteraciones
    iniciales con la vecindad más grande fija (warmup_fixed_ell).
    """

    def __init__(self, rows: int = 10, cols: int = 10, topology: str = "rectangular",
                 n_iter: int = 300, burn_in: int = 150, thin: int = 5,
                 ell_grid: np.ndarray | None = None, warmup_fixed_ell: int = 30,
                 priors: Priors | None = None, standardize: bool = True,
                 unknown_quantile: float = 0.01, random_state: int | None = 0,
                 chunk: int = 50_000):
        if burn_in >= n_iter:
            raise ValueError("burn_in debe ser menor que n_iter")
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
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("x debe ser una matriz (n, p) con n >= 2")
        v = np.ones(x.shape[0]) if sample_weight is None else np.asarray(sample_weight, float)
        if v.shape != (x.shape[0],) or np.any(v <= 0):
            raise ValueError("sample_weight debe ser positivo y de longitud n")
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
        """log p(x | datos) promediando sobre las muestras a posteriori."""
        return self._log_predictive_scaled(self._scale(np.asarray(x, float)))

    def unknown_profile(self, x: np.ndarray) -> np.ndarray:
        """True si la densidad predictiva queda por debajo del cuantil fijado en el ajuste."""
        return self.log_predictive(x) < self.unknown_threshold_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Pertenencia blanda media a posteriori, (n, K)."""
        xs = self._scale(np.asarray(x, float))
        post = self.posterior_
        return np.mean([membership(xs, w, t, lp)
                        for w, t, lp in zip(post.w, post.tau2, post.log_pi, strict=True)], axis=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Nodo más probable de cada punto."""
        return self.predict_proba(x).argmax(1)

    def node_correlation(self) -> np.ndarray:
        """C(ℓ̂) con ℓ̂ la mediana a posteriori: prior de vecindad para otros modelos."""
        return grid.correlation(self.dist_, float(np.median(self.ell_posterior_)))

    # ------------------------------------------------------------------ calidad del mapa
    def quantization_error(self, x: np.ndarray) -> float:
        x = np.asarray(x, float)
        d = np.sqrt(((x[:, None, :] - self.weights_mean_[None]) ** 2).sum(-1))
        return float(d.min(1).mean())

    def topographic_error(self, x: np.ndarray) -> float:
        """Proporción de puntos cuyos dos nodos más cercanos no son vecinos en el mapa."""
        x = np.asarray(x, float)
        d = ((x[:, None, :] - self.weights_mean_[None]) ** 2).sum(-1)
        best2 = np.argsort(d, axis=1)[:, :2]
        adj = grid.neighbours(self.dist_)
        return float(1.0 - adj[best2[:, 0], best2[:, 1]].mean())

    def topology_preservation(self) -> float:
        """Correlación de Spearman entre distancias en el mapa y entre prototipos.

        El error topográfico de Kohonen penaliza que dos nodos lejanos representen el
        mismo grupo, algo que el modelo bayesiano permite; esta medida compara el orden
        global del mapa y es la que se usa como criterio de calidad.
        """
        from scipy.stats import spearmanr

        w = self.weights_mean_
        iu = np.triu_indices(w.shape[0], 1)
        proto = np.sqrt(((w[:, None, :] - w[None]) ** 2).sum(-1))
        return float(spearmanr(self.dist_[iu], proto[iu]).correlation)

    def u_matrix(self) -> np.ndarray:
        adj = grid.neighbours(self.dist_)
        w = self.weights_mean_
        out = np.zeros(w.shape[0])
        for k in range(w.shape[0]):
            nb = np.where(adj[k])[0]
            out[k] = np.linalg.norm(w[nb] - w[k], axis=1).mean() if nb.size else 0.0
        return out.reshape(self.rows, self.cols)
