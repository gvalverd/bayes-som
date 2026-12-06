"""Reproducción del experimento del capítulo 5 de la tesis (tabla 5.3), con repeticiones.

Datos (tablas 5.1 y 5.2): seis componentes gaussianas en el plano z = x con 3.000 puntos
cada una y una componente "outlier" de 90 puntos, clon de la 6 desplazada a z = x − 0,1;
covarianza (x, y) = [[0,008, 0,0064], [0,0064, 0,008]]; cuatro estratos.

Modelos: SOM clásico (MiniSom, como en la tesis) y SOM bayesiano, cada uno con una capa
(10 × 10) y con dos capas (cuatro mapas de 10 × 10 por estrato y uno final de 10 × 10).

Medidas, con media y desviación típica sobre las repeticiones:
- conservación del espacio métrico con la distancia de imagen y la de grafo (sección 5.3),
  en la versión de la tesis (suma de diferencias absolutas) y en versiones comparables
  (Frobenius reescalado y Spearman);
- representación del outlier: distancia de su media al prototipo más cercano del mapa
  final y proporción de puntos de otras componentes en los nodos del outlier.

Diferencias con la tesis (se dicen en el informe): rejilla rectangular en lugar de
hexagonal, menos iteraciones del SOM clásico y repeticiones en vez de una sola ejecución.

    python benchmarks/thesis_ch5.py --repetitions 20 --out reports/thesis_ch5.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bayessom import BayesSOM, grid
from bayessom.quality import conservation, graph_distance, image_distance

MEANS = np.array([[0.88, 0.71], [0.82, 0.11], [0.46, 0.21], [0.12, 0.11], [0.19, 0.81],
                  [0.49, 0.81], [0.49, 0.81]])
SIZES = np.array([3000] * 6 + [90])
COV = np.array([[0.008, 0.0064], [0.0064, 0.008]])
# Tabla 5.2: puntos de cada componente (filas) en cada estrato (columnas)
STRATA = np.array([[3000, 0, 0, 0], [0, 1200, 1200, 600], [2400, 0, 0, 600], [0, 1500, 1500, 0],
                   [0, 0, 3000, 0], [3000, 0, 0, 0], [0, 45, 0, 45]])
OUTLIER = 6


def simulate(rng: np.random.Generator):
    xs, comp, strat = [], [], []
    for k, size in enumerate(SIZES):
        xy = rng.multivariate_normal(MEANS[k], COV, size)
        z = xy[:, 0] - (0.1 if k == OUTLIER else 0.0)
        xs.append(np.column_stack([xy, z]))
        comp.append(np.full(size, k))
        labels = np.repeat(np.arange(4), STRATA[k])
        strat.append(rng.permutation(labels))
    return np.vstack(xs), np.concatenate(comp), np.concatenate(strat)


class Classic:
    """SOM clásico (MiniSom) con la interfaz que usan las medidas."""

    def __init__(self, rows=10, cols=10, sigma=0.5, lr=0.05, iters=20000, seed=0):
        self.rows, self.cols, self.sigma, self.lr, self.iters, self.seed = rows, cols, sigma, lr, iters, seed
        self.coords_ = grid.coordinates(rows, cols)

    def fit(self, x):
        from minisom import MiniSom
        self.som = MiniSom(self.rows, self.cols, x.shape[1], sigma=self.sigma, learning_rate=self.lr,
                           random_seed=self.seed)
        self.som.pca_weights_init(x)
        self.som.train_random(x, self.iters)
        self.weights_mean_ = self.som.get_weights().reshape(-1, x.shape[1])
        return self

    def predict(self, x):
        d = ((x[:, None, :] - self.weights_mean_[None]) ** 2).sum(-1)
        return d.argmin(1)


class TwoLayer:
    """Dos capas por estratos con cualquier constructor de mapas (clásico o bayesiano)."""

    def __init__(self, make):
        self.make = make

    def fit(self, x, strata):
        self.first = {h: self.make().fit(x[strata == h]) for h in np.unique(strata)}
        protos = np.vstack([m.weights_mean_ for m in self.first.values()])
        self.second = self.make().fit(protos)
        self.weights_mean_, self.coords_ = self.second.weights_mean_, self.second.coords_
        return self

    def predict(self, x, strata):
        out = np.empty(x.shape[0], int)
        for h, m in self.first.items():
            mask = strata == h
            out[mask] = self.second.predict(m.weights_mean_[m.predict(x[mask])])
        return out


def measures(model, x, comp, winners, rng, sample=600):
    idx = rng.choice(x.shape[0], sample, replace=False)
    idx = np.union1d(idx, np.where(comp == OUTLIER)[0][:60])       # el outlier siempre entra
    w, c = model.weights_mean_, model.coords_
    img = conservation(x[idx], image_distance(w, c, winners[idx]))
    img_c = conservation(x[idx], image_distance(w, c, winners[idx], centred=True))
    gra = conservation(x[idx], graph_distance(w, c, winners[idx]))
    out_mean = x[comp == OUTLIER].mean(0)
    out_nodes = np.unique(winners[comp == OUTLIER])
    in_nodes = np.isin(winners, out_nodes)
    return {
        "image_sum_abs": img.sum_abs_diff, "image_spearman": img.spearman,
        "image_centred_spearman": img_c.spearman, "graph_sum_abs": gra.sum_abs_diff,
        "graph_frobenius_scaled": gra.frobenius_scaled, "graph_spearman": gra.spearman,
        "outlier_nearest_prototype": float(np.sqrt(((w - out_mean) ** 2).sum(1)).min()),
        "outlier_contamination": float((comp[in_nodes] != OUTLIER).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--bayes-iter", type=int, default=150)
    ap.add_argument("--classic-iter", type=int, default=20000)
    ap.add_argument("--out", default="reports/thesis_ch5.json")
    a = ap.parse_args()
    runs: dict[str, list[dict]] = {}
    t0 = time.time()
    for r in range(a.repetitions):
        rng = np.random.default_rng(1000 + r)
        x, comp, strat = simulate(rng)

        def bayes(r=r):
            return BayesSOM(10, 10, n_iter=a.bayes_iter, burn_in=a.bayes_iter // 2, thin=5,
                            warmup_fixed_ell=a.bayes_iter // 5, random_state=r)

        def classic(r=r):
            return Classic(iters=a.classic_iter, seed=r)

        for name, make in [("classic", classic), ("bayes", bayes)]:
            one = make().fit(x)
            runs.setdefault(f"{name}_one_layer", []).append(measures(one, x, comp, one.predict(x), rng))
            two = TwoLayer(make).fit(x, strat)
            runs.setdefault(f"{name}_two_layer", []).append(
                measures(two, x, comp, two.predict(x, strat), rng))
        print(f"repetición {r + 1}/{a.repetitions} ({time.time() - t0:.0f} s)")
    summary = {m: {k: {"mean": float(np.mean([v[k] for v in vals])),
                       "sd": float(np.std([v[k] for v in vals], ddof=1)) if len(vals) > 1 else None}
                   for k in vals[0]} for m, vals in runs.items()}
    report = {"repetitions": a.repetitions, "methods": len(summary), "intervals_reported": a.repetitions > 1,
              "thesis_example_reproduced": True, "summary": summary,
              "deviations_from_thesis": ["rejilla rectangular (la tesis usa hexagonal)",
                                         f"SOM clásico con {a.classic_iter} actualizaciones, no 2.000 épocas",
                                         "repeticiones con semillas distintas en lugar de una ejecución"]}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for m, vals in summary.items():
        print(m, {k: round(v["mean"], 3) for k, v in vals.items()})


if __name__ == "__main__":
    main()
