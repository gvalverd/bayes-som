"""SOM bayesiano de dos capas por estratos (spec/MODELO.md, sección 5)."""

from __future__ import annotations

import numpy as np

from .model import BayesSOM


class TwoLayerBayesSOM:
    """Un mapa por estrato y un segundo mapa sobre sus prototipos.

    Cada estrato entra en el segundo mapa con el mismo peso total, así que un estrato
    pequeño no se diluye en sus vecinos grandes (resultado de la tesis UCM, 2023).
    """

    def __init__(self, first: dict | None = None, second: dict | None = None):
        self.first_kwargs = {"rows": 4, "cols": 4, **(first or {})}
        self.second_kwargs = {"rows": 8, "cols": 8, **(second or {})}

    def fit(self, x: np.ndarray, strata: np.ndarray) -> TwoLayerBayesSOM:
        x = np.asarray(x, float)
        strata = np.asarray(strata)
        self.mean_ = x.mean(0)
        sd = x.std(0)
        self.std_ = np.where(sd > 0, sd, 1.0)
        xs = (x - self.mean_) / self.std_
        self.strata_ = np.unique(strata)
        self.first_ = {}
        protos, weights, owner = [], [], []
        total = sum(self.first_kwargs["rows"] * self.first_kwargs["cols"] for _ in self.strata_)
        per_stratum = total / len(self.strata_)
        for h in self.strata_:
            som = BayesSOM(**{**self.first_kwargs, "standardize": False}).fit(xs[strata == h])
            self.first_[h] = som
            k_h = som.weights_mean_.shape[0]
            protos.append(som.weights_mean_)
            weights.append(np.full(k_h, per_stratum / k_h))
            owner.append(np.full(k_h, h))
        self.prototypes_ = np.vstack(protos)
        self.prototype_stratum_ = np.concatenate(owner)
        self.second_ = BayesSOM(**{**self.second_kwargs, "standardize": False}).fit(
            self.prototypes_, sample_weight=np.concatenate(weights))
        return self

    def predict_proba(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        """P(nodo2 = k | x) = Σ_l P(nodo1 = l | x) P(nodo2 = k | prototipo l)."""
        xs = (np.asarray(x, float) - self.mean_) / self.std_
        strata = np.asarray(strata)
        out = np.zeros((xs.shape[0], self.second_.rows * self.second_.cols))
        for h in self.strata_:
            mask = strata == h
            if not mask.any():
                continue
            p1 = self.first_[h].predict_proba(xs[mask])
            p2 = self.second_.predict_proba(self.first_[h].weights_mean_)
            out[mask] = p1 @ p2
        unknown = ~np.isin(strata, self.strata_)
        if unknown.any():
            raise ValueError(f"Estratos sin mapa: {sorted(set(strata[unknown]))}")
        return out

    def predict(self, x: np.ndarray, strata: np.ndarray) -> np.ndarray:
        return self.predict_proba(x, strata).argmax(1)
