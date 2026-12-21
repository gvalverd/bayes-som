"""Two-layer Bayesian SOM by strata (``spec/MODELO.md``, section 5).

The first layer fits one map per stratum; the second, one map on the prototypes of all
strata. Because each stratum enters the second map with the same total weight, a small
but relevant stratum keeps its own nodes instead of being absorbed by a large neighbour.

Options of the second layer:

- larger final map: ``second={"rows": 15, "cols": 15}``;
- weighting of the prototypes: ``weighting="stratum"`` (each stratum weighs the same, the
  default), ``"uniform"`` (each prototype weighs 1) or ``"rare"`` (within a stratum, more
  weight to nodes with few points, proportional to ``1/sqrt(n_l)``);
- low noise: ``second_noise=0.01`` sets an informative prior on ``τ²`` centred on that value
  (standardised units), so that the final map does not treat small differences between
  prototypes as noise;
- hierarchical label: `TwoLayerBayesSOM.predict_hierarchical` returns
  (stratum, first-layer node, final node);
- prototypes as distributions: ``representation="draws"`` passes posterior draws of each
  prototype, ``"whiten"`` measures in the Mahalanobis metric of the within-node scatter,
  and ``"mean_sd"`` appends the per-dimension standard deviation of each node's points.

`TwoLayerBayesSOM.refit_second` reuses the first layer and refits only the second.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from .model import BayesSOM, Priors

WEIGHTINGS = ("stratum", "uniform", "rare")
REPRESENTATIONS = ("mean", "draws", "whiten", "mean_sd")


class TwoLayerBayesSOM:
    """One Bayesian SOM per stratum and a second Bayesian SOM on their prototypes.

    Parameters
    ----------
    first : dict, optional
        Keyword arguments of `BayesSOM` for each first-layer map. Defaults to a
        4 x 4 map.
    second : dict, optional
        Keyword arguments of `BayesSOM` for the final map. Defaults to an 8 x 8 map.
    weighting : {"stratum", "uniform", "rare"}, default="stratum"
        Weight of each prototype in the final map; see the module documentation.
    representation : {"mean", "draws", "whiten", "mean_sd"}, default="mean"
        How each first-layer prototype is passed to the final map.
    second_noise : float, optional
        If given, prior mean of the noise variance ``τ²`` of the final map, in standardised
        units.
    n_draws : int, default=10
        Posterior draws per prototype with ``representation="draws"``.
    whiten_ridge : float, default=0.01
        Ridge, relative to the largest eigenvalue, added to the within-node covariance
        with ``representation="whiten"``.
    noise_strength : float, default=50.0
        Strength (shape minus one) of the prior set by ``second_noise``.

    Attributes
    ----------
    first_ : dict
        Fitted first-layer `BayesSOM` of each stratum.
    second_ : BayesSOM
        Fitted final map.
    strata_ : ndarray
        Sorted labels of the strata seen in ``fit``.
    prototypes_ : ndarray of shape (sum K_h, p)
        First-layer prototypes of all strata, standardised scale.
    prototype_stratum_ : ndarray
        Stratum of each row of ``prototypes_``.
    weights_mean_ : ndarray of shape (K2, p)
        Prototypes of the final map, original scale.
    coords_ : ndarray of shape (K2, 2)
        Node coordinates of the final map.

    See Also
    --------
    BayesSOM : the one-layer model used in both layers.

    Notes
    -----
    Membership to the final map combines both layers:
    ``P(node2 = k | x) = Σ_l P(node1 = l | x) P(node2 = k | prototype l)``.

    References
    ----------
    G. Valverde, J. M. Mira McWilliams and B. González-Pérez, "One-Layer vs. Two-Layer
    SOM in the Context of Outlier Identification: A Simulation Study", *Applied
    Sciences* 11(14), 6241 (2021). https://doi.org/10.3390/app11146241

    Examples
    --------
    A small stratum (20 points) next to a large one (400 points):

    >>> import numpy as np
    >>> from bayessom import TwoLayerBayesSOM
    >>> rng = np.random.default_rng(0)
    >>> x = np.vstack([rng.normal(0.0, 1.0, (400, 2)), rng.normal(1.5, 0.2, (20, 2))])
    >>> strata = np.array([0] * 400 + [1] * 20)
    >>> fast = {"n_iter": 60, "burn_in": 30, "warmup_fixed_ell": 10}
    >>> model = TwoLayerBayesSOM(first={"rows": 3, "cols": 3, **fast},
    ...                          second={"rows": 5, "cols": 5, **fast}).fit(x, strata)
    >>> model.predict(x, strata).shape
    (420,)
    >>> model.predict_hierarchical(x[:2], strata[:2]).dtype.names
    ('stratum', 'node1', 'node2')
    """

    def __init__(self, first: dict | None = None, second: dict | None = None,
                 weighting: str = "stratum", representation: str = "mean",
                 second_noise: float | None = None, n_draws: int = 10,
                 whiten_ridge: float = 1e-2, noise_strength: float = 50.0):
        self.first_kwargs = {"rows": 4, "cols": 4, **(first or {})}
        self.second_kwargs = {"rows": 8, "cols": 8, **(second or {})}
        self.weighting = weighting
        self.representation = representation
        self.second_noise = second_noise
        self.n_draws = n_draws
        self.whiten_ridge = whiten_ridge
        self.noise_strength = noise_strength
        self._validate()

    def _validate(self) -> None:
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting debe ser uno de {WEIGHTINGS}")
        if self.representation not in REPRESENTATIONS:
            raise ValueError(f"representation debe ser una de {REPRESENTATIONS}")

    # ------------------------------------------------------------------ primera capa
    def fit(self, x: np.ndarray, strata: np.ndarray) -> TwoLayerBayesSOM:
        """Fit one map per stratum, then the final map on their prototypes.

        Parameters
        ----------
        x : array-like of shape (n, p)
            Data. Variables are standardised once, over all strata.
        strata : array-like of shape (n,)
            Stratum label of each point. Each stratum needs enough points for its map.

        Returns
        -------
        TwoLayerBayesSOM
            The fitted model (``self``).
        """
        x = np.asarray(x, float)
        strata = np.asarray(strata)
        self.mean_ = x.mean(0)
        sd = x.std(0)
        self.std_ = np.where(sd > 0, sd, 1.0)
        xs = (x - self.mean_) / self.std_
        p = xs.shape[1]
        self.strata_ = np.unique(strata)
        self.first_, self.node_n_, self.node_var_ = {}, {}, {}
        cov_num = np.zeros((p, p))
        for h in self.strata_:
            xh = xs[strata == h]
            som = BayesSOM(**{**self.first_kwargs, "standardize": False}).fit(xh)
            self.first_[h] = som
            # puntos y dispersión de cada nodo con la pertenencia blanda
            prob = som.predict_proba(xh)
            n = prob.sum(0)
            var = np.zeros_like(som.weights_mean_)
            for k in range(prob.shape[1]):
                r = xh - som.weights_mean_[k]
                rw = r * prob[:, k:k + 1]
                var[k] = (rw * r).sum(0) / max(n[k], 1e-9)
                cov_num += rw.T @ r
            self.node_n_[h], self.node_var_[h] = n, var
        self.within_cov_ = cov_num / xs.shape[0]
        self.prototypes_ = np.vstack([self.first_[h].weights_mean_ for h in self.strata_])
        self.prototype_stratum_ = np.concatenate(
            [np.full(self.first_[h].weights_mean_.shape[0], h) for h in self.strata_])
        return self._fit_second()

    def refit_second(self, **options) -> TwoLayerBayesSOM:
        """Copy of the model with the same first layer and a refitted second layer.

        Parameters
        ----------
        **options
            Any of ``second`` (merged with the current settings), ``weighting``,
            ``representation``, ``second_noise``, ``n_draws``, ``whiten_ridge`` and
            ``noise_strength``.

        Returns
        -------
        TwoLayerBayesSOM
            A new fitted model; ``self`` is not modified.

        Raises
        ------
        TypeError
            For an unknown option.

        Examples
        --------
        >>> bigger = model.refit_second(second={"rows": 6, "cols": 6})  # doctest: +SKIP
        """
        new = copy.copy(self)
        for key, val in options.items():
            if key == "second":
                new.second_kwargs = {**self.second_kwargs, **val}
            elif key in ("weighting", "representation", "second_noise", "n_draws",
                         "whiten_ridge", "noise_strength"):
                setattr(new, key, val)
            else:
                raise TypeError(f"opción desconocida: {key}")
        new._validate()
        return new._fit_second()

    # ------------------------------------------------------------------ segunda capa
    def _weights(self) -> dict:
        k_tot = sum(len(self.node_n_[h]) for h in self.strata_)
        per_stratum = k_tot / len(self.strata_)
        out = {}
        for h in self.strata_:
            n = self.node_n_[h]
            if self.weighting == "uniform":
                out[h] = np.ones(len(n))
            elif self.weighting == "stratum":
                out[h] = np.full(len(n), per_stratum / len(n))
            else:                                   # rare: 1/√n dentro del estrato
                r = 1.0 / np.sqrt(n + 1.0)
                out[h] = per_stratum * r / r.sum()
        return out

    def _inputs(self, h) -> np.ndarray:
        """Coordenadas de los prototipos del estrato h para el mapa final.

        Devuelve (K_h, p') o, con ``representation="draws"``, (K_h, D, p).
        """
        som = self.first_[h]
        if self.representation == "draws":
            draws = np.stack(som.posterior_.w)                 # (S, K_h, p)
            rng = np.random.default_rng(0)
            pick = rng.choice(draws.shape[0], min(self.n_draws, draws.shape[0]), replace=False)
            return np.transpose(draws[pick], (1, 0, 2))
        if self.representation == "whiten":
            return som.weights_mean_ @ self.whitener_
        if self.representation == "mean_sd":
            return np.hstack([som.weights_mean_, np.sqrt(self.node_var_[h])])
        return som.weights_mean_

    def _fit_second(self) -> TwoLayerBayesSOM:
        weights = self._weights()
        kw = {**self.second_kwargs, "standardize": False}
        if self.second_noise is not None:
            a = self.noise_strength
            kw["priors"] = replace(kw.get("priors") or Priors(), a_tau=a + 1.0,
                                   b_tau=a * self.second_noise)
        if self.representation == "whiten":
            vals, vecs = np.linalg.eigh(self.within_cov_)
            vals = np.clip(vals, 0, None) + self.whiten_ridge * vals.max()
            self.whitener_ = vecs / np.sqrt(vals)
        self.second_input_ = {h: self._inputs(h) for h in self.strata_}
        rows, sw = [], []
        for h in self.strata_:
            z, v = self.second_input_[h], weights[h]
            if z.ndim == 3:
                rows.append(z.reshape(-1, z.shape[-1]))
                sw.append(np.repeat(v / z.shape[1], z.shape[1]))
            else:
                rows.append(z)
                sw.append(v)
        self.second_ = BayesSOM(**kw).fit(np.vstack(rows), sample_weight=np.concatenate(sw))
        self.proto_proba_ = {h: self._proto_proba(h) for h in self.strata_}
        self.weights_mean_ = self._final_prototypes(weights)
        return self

    def _proto_proba(self, h) -> np.ndarray:
        """P(nodo2 | prototipo l); con muestras, la media sobre ellas."""
        z = self.second_input_[h]
        if z.ndim == 3:
            k_h, d, p = z.shape
            return self.second_.predict_proba(z.reshape(-1, p)).reshape(k_h, d, -1).mean(1)
        return self.second_.predict_proba(z)

    def _final_prototypes(self, weights: dict) -> np.ndarray:
        """Prototipos del mapa final en la escala de los datos.

        Con ``representation="mean"`` son los pesos del segundo mapa. En las demás, el mapa
        final vive en otro espacio y su prototipo es la media de los prototipos de la
        primera capa ponderada por P(nodo2 | prototipo) y por el peso de cada uno.
        """
        if self.representation == "mean":
            w = self.second_.weights_mean_
        else:
            num = sum((weights[h][:, None] * self.proto_proba_[h]).T @ self.first_[h].weights_mean_
                      for h in self.strata_)
            den = sum((weights[h][:, None] * self.proto_proba_[h]).sum(0) for h in self.strata_)
            w = num / np.maximum(den, 1e-12)[:, None]
        return w * self.std_ + self.mean_

    @property
    def coords_(self) -> np.ndarray:
        """Node coordinates of the final map, shape (K2, 2)."""
        return self.second_.coords_

    def node_correlation(self) -> np.ndarray:
        """Estimated correlation between the nodes of the final map.

        See `BayesSOM.node_correlation`.

        Returns
        -------
        ndarray of shape (K2, K2)
        """
        return self.second_.node_correlation()

    # ------------------------------------------------------------------ inferencia
    def first_layer_proba(self, x: np.ndarray, strata: np.ndarray) -> dict:
        """First-layer membership of the points of each stratum.

        Parameters
        ----------
        x : array-like of shape (m, p)
        strata : array-like of shape (m,)

        Returns
        -------
        dict
            ``{stratum: (mask, P(node1 | x))}`` for each stratum present in ``strata``;
            ``mask`` selects its points and the matrix has one row per selected point.

        Raises
        ------
        ValueError
            If ``strata`` contains a label not seen in ``fit``.
        """
        xs = (np.asarray(x, float) - self.mean_) / self.std_
        strata = np.asarray(strata)
        unknown = ~np.isin(strata, self.strata_)
        if unknown.any():
            raise ValueError(f"Estratos sin mapa: {sorted(set(strata[unknown]))}")
        return {h: (strata == h, self.first_[h].predict_proba(xs[strata == h]))
                for h in self.strata_ if (strata == h).any()}

    def predict_proba(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        """Soft membership to the nodes of the final map.

        ``P(node2 = k | x) = Σ_l P(node1 = l | x) P(node2 = k | prototype l)``.

        Parameters
        ----------
        x : array-like of shape (m, p)
        strata : array-like of shape (m,)

        Returns
        -------
        ndarray of shape (m, K2)
            Rows sum to 1.
        """
        out = np.zeros((np.asarray(x).shape[0], self.second_.rows * self.second_.cols))
        for h, (mask, p1) in self.first_layer_proba(x, strata).items():
            out[mask] = p1 @ self.proto_proba_[h]
        return out

    def predict(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        """Most probable node of the final map for each point.

        Parameters
        ----------
        x : array-like of shape (m, p)
        strata : array-like of shape (m,)

        Returns
        -------
        ndarray of int, shape (m,)
        """
        return self.predict_proba(x, strata).argmax(1)

    def first_layer_nodes(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        """Most probable first-layer node of each point, within its stratum's map.

        Parameters
        ----------
        x : array-like of shape (m, p)
        strata : array-like of shape (m,)

        Returns
        -------
        ndarray of int, shape (m,)
        """
        out = np.empty(np.asarray(x).shape[0], int)
        for mask, p1 in self.first_layer_proba(x, strata).values():
            out[mask] = p1.argmax(1)
        return out

    def predict_hierarchical(self, x: np.ndarray, strata: np.ndarray) -> np.recarray:
        """Hierarchical label of each point: stratum, first-layer node and final node.

        Parameters
        ----------
        x : array-like of shape (m, p)
        strata : array-like of shape (m,)

        Returns
        -------
        numpy.recarray of shape (m,)
            Fields ``stratum``, ``node1`` and ``node2``.
        """
        strata = np.asarray(strata)
        return np.rec.fromarrays([strata, self.first_layer_nodes(x, strata), self.predict(x, strata)],
                                 names="stratum,node1,node2")
