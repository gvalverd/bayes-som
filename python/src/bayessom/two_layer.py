"""SOM bayesiano de dos capas por estratos (spec/MODELO.md, sección 5).

La primera capa ajusta un mapa por estrato; la segunda, un mapa sobre los prototipos de
todos los estratos. Variantes de la segunda capa (tarea B18):

- V1, mapa final mayor: ``second={"rows": 15, "cols": 15}``.
- V2, pesos: ``weighting="stratum"`` (cada estrato pesa lo mismo, por defecto),
  ``"uniform"`` (cada prototipo pesa 1) o ``"rare"`` (dentro de cada estrato, más peso a
  los nodos con pocos puntos, proporcional a 1/√n_l).
- V3, ruido bajo: ``second_noise=0.01`` fija un prior informativo de τ² centrado en ese
  valor (unidades estandarizadas), para que el mapa final no absorba como ruido las
  diferencias pequeñas entre prototipos.
- V4, etiqueta jerárquica: ``predict_hierarchical`` devuelve (estrato, nodo 1, nodo 2).
- V5, media y desviación: el prototipo entra como distribución, no como punto.
  ``representation="draws"`` pasa muestras de la posterior de cada prototipo (media y
  desviación posteriores); ``"whiten"`` mide en la métrica de Mahalanobis de la dispersión
  de los puntos alrededor de su prototipo (covarianza conjunta de los residuos), y
  ``"mean_sd"`` añade al prototipo la desviación típica de sus puntos por dimensión.

``refit_second`` reutiliza la primera capa y ajusta solo la segunda con otras opciones.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from .model import BayesSOM, Priors

WEIGHTINGS = ("stratum", "uniform", "rare")
REPRESENTATIONS = ("mean", "draws", "whiten", "mean_sd")


class TwoLayerBayesSOM:
    """Un mapa por estrato y un segundo mapa sobre sus prototipos.

    Con ``weighting="stratum"`` cada estrato entra en el segundo mapa con el mismo peso
    total, así que un estrato pequeño no se diluye en sus vecinos grandes (resultado de la
    tesis UCM, 2023).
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
        """Copia con la misma primera capa y la segunda ajustada con otras opciones."""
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
        return self.second_.coords_

    def node_correlation(self) -> np.ndarray:
        return self.second_.node_correlation()

    # ------------------------------------------------------------------ inferencia
    def first_layer_proba(self, x: np.ndarray, strata: np.ndarray) -> dict:
        """{estrato: (máscara, P(nodo1 | x))} para los puntos de cada estrato."""
        xs = (np.asarray(x, float) - self.mean_) / self.std_
        strata = np.asarray(strata)
        unknown = ~np.isin(strata, self.strata_)
        if unknown.any():
            raise ValueError(f"Estratos sin mapa: {sorted(set(strata[unknown]))}")
        return {h: (strata == h, self.first_[h].predict_proba(xs[strata == h]))
                for h in self.strata_ if (strata == h).any()}

    def predict_proba(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        """P(nodo2 = k | x) = Σ_l P(nodo1 = l | x) P(nodo2 = k | prototipo l)."""
        out = np.zeros((np.asarray(x).shape[0], self.second_.rows * self.second_.cols))
        for h, (mask, p1) in self.first_layer_proba(x, strata).items():
            out[mask] = p1 @ self.proto_proba_[h]
        return out

    def predict(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        return self.predict_proba(x, strata).argmax(1)

    def first_layer_nodes(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        """Nodo más probable de la primera capa (dentro del mapa de su estrato)."""
        out = np.empty(np.asarray(x).shape[0], int)
        for mask, p1 in self.first_layer_proba(x, strata).values():
            out[mask] = p1.argmax(1)
        return out

    def predict_hierarchical(self, x: np.ndarray, strata: np.ndarray) -> np.recarray:
        """Etiqueta (estrato, nodo de la primera capa, nodo del mapa final), V4."""
        strata = np.asarray(strata)
        return np.rec.fromarrays([strata, self.first_layer_nodes(x, strata), self.predict(x, strata)],
                                 names="stratum,node1,node2")
