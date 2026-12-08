"""Experimento del capítulo 5 de la tesis (tabla 5.3), con repeticiones (tarea B06).

Datos (tablas 5.1 y 5.2 de la tesis, diseño del artículo de Applied Sciences de 2021):
seis componentes gaussianas en el plano z = x con 3.000 puntos cada una y un outlier de
90 puntos, clon de la componente 6 desplazado a z = x − 0,1; covarianza (x, y) =
[[0,008, 0,0064], [0,0064, 0,008]]; cuatro estratos. Los datos se simulan de nuevo en cada
repetición, así que los valores de la tabla 5.3 (una sola ejecución) no se reproducen
exactamente: lo que se compara es la conclusión, con medias e intervalos.

Modelos: SOM clásico (MiniSom) y SOM bayesiano, cada uno con una capa (10 × 10) y con dos
capas (un mapa de 10 × 10 por estrato y uno final de 10 × 10 sobre sus prototipos).

Medidas por repetición y modelo:
- conservación del espacio métrico (``bayessom.quality``) con la distancia de imagen y la
  de grafo de la tesis (suma de diferencias absolutas, Frobenius reescalado, stress con
  escala óptima y Spearman) y,
  con la imagen de pertenencia de cada punto, las variantes (a) y (b), el grafo esperado,
  Wasserstein e IMED (Spearman). El SOM clásico usa la imagen 0/1 del ganador;
- representación del outlier: contaminación de sus nodos en el mapa final y, en dos capas,
  en la primera capa; distancia de su media al prototipo más cercano; aislamiento como en
  el artículo de 2021 (distancia media del representante de cada punto del outlier a la
  media del outlier).

    python benchmarks/thesis_ch5.py --repetitions 20 --workers 6 --topology hexagonal

Escribe un JSON con el resumen y un CSV con una fila por repetición y modelo (para las
comparaciones pareadas del cuaderno de análisis, que se guarda con los resultados).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# un hilo de BLAS por proceso: el paralelismo va por repeticiones (antes de importar numpy)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

MEANS = np.array([[0.88, 0.71], [0.82, 0.11], [0.46, 0.21], [0.12, 0.11], [0.19, 0.81],
                  [0.49, 0.81], [0.49, 0.81]])
SIZES = np.array([3000] * 6 + [90])
COV = np.array([[0.008, 0.0064], [0.0064, 0.008]])
# Tabla 5.2: puntos de cada componente (filas) en cada estrato (columnas)
STRATA = np.array([[3000, 0, 0, 0], [0, 1200, 1200, 600], [2400, 0, 0, 600], [0, 1500, 1500, 0],
                   [0, 0, 3000, 0], [3000, 0, 0, 0], [0, 45, 0, 45]])
OUTLIER = 6
MODELS = ["classic_one_layer", "classic_two_layer", "bayes_one_layer", "bayes_two_layer"]


def simulate(rng: np.random.Generator):
    xs, comp, strat = [], [], []
    for k, size in enumerate(SIZES):
        xy = rng.multivariate_normal(MEANS[k], COV, size)
        z = xy[:, 0] - (0.1 if k == OUTLIER else 0.0)
        xs.append(np.column_stack([xy, z]))
        comp.append(np.full(size, k))
        strat.append(rng.permutation(np.repeat(np.arange(4), STRATA[k])))
    return np.vstack(xs), np.concatenate(comp), np.concatenate(strat)


class Classic:
    """SOM clásico (MiniSom) con la interfaz que usan las medidas."""

    def __init__(self, rows=10, cols=10, topology="rectangular", sigma=0.5, lr=0.05,
                 iters=20000, seed=0):
        from bayessom import grid
        self.rows, self.cols, self.topology = rows, cols, topology
        self.sigma, self.lr, self.iters, self.seed = sigma, lr, iters, seed
        self.coords_ = grid.coordinates(rows, cols, topology)

    def fit(self, x):
        from minisom import MiniSom
        self.som = MiniSom(self.rows, self.cols, x.shape[1], sigma=self.sigma, learning_rate=self.lr,
                           topology=self.topology, random_seed=self.seed)
        self.som.pca_weights_init(x)
        self.som.train_random(x, self.iters)
        self.weights_mean_ = self.som.get_weights().reshape(-1, x.shape[1])
        return self

    def predict(self, x):
        return ((x[:, None, :] - self.weights_mean_[None]) ** 2).sum(-1).argmin(1)


class TwoLayer:
    """Dos capas por estratos con cualquier constructor de mapas (clásico o bayesiano).

    Si los mapas dan pertenencia blanda, la del mapa final se compone como en
    spec/MODELO.md: P(nodo2 = k | x) = Σ_l P(nodo1 = l | x) P(nodo2 = k | prototipo l).
    """

    def __init__(self, make):
        self.make = make

    def fit(self, x, strata):
        self.first = {h: self.make().fit(x[strata == h]) for h in np.unique(strata)}
        protos = np.vstack([m.weights_mean_ for m in self.first.values()])
        self.second = self.make().fit(protos)
        self.weights_mean_, self.coords_ = self.second.weights_mean_, self.second.coords_
        self.soft = hasattr(self.second, "predict_proba")
        return self

    def first_layer_nodes(self, x, strata):
        """Nodo de la primera capa como etiqueta (estrato, nodo) codificada en un entero."""
        out = np.empty(x.shape[0], int)
        for h, m in self.first.items():
            mask = strata == h
            out[mask] = h * 10_000 + m.predict(x[mask])
        return out

    def predict(self, x, strata):
        out = np.empty(x.shape[0], int)
        for h, m in self.first.items():
            mask = strata == h
            out[mask] = self.second.predict(m.weights_mean_[m.predict(x[mask])])
        return out

    def predict_proba(self, x, strata):
        k = self.weights_mean_.shape[0]
        out = np.empty((x.shape[0], k))
        for h, m in self.first.items():
            mask = strata == h
            out[mask] = m.predict_proba(x[mask]) @ self.second.predict_proba(m.weights_mean_)
        return out


def contamination(nodes: np.ndarray, comp: np.ndarray) -> float:
    """Proporción de puntos de otras componentes en los nodos que recogen al outlier."""
    in_nodes = np.isin(nodes, np.unique(nodes[comp == OUTLIER]))
    return float((comp[in_nodes] != OUTLIER).mean())


def measures(model, x, comp, winners, images, idx, ot_idx, first_nodes=None) -> dict:
    from bayessom.quality import (
        conservation,
        energy_image_distance,
        expected_distance,
        graph_distance,
        grid_kernel,
        image_distance,
        imed_distance,
        intensity,
        joint_image_distance,
        node_cost,
        wasserstein_distance,
    )
    w, c = model.weights_mean_, model.coords_
    xs, win, img = x[idx], winners[idx], images[idx]
    delta = node_cost(w, c, "delta")
    final = getattr(model, "second", model)          # en dos capas, el mapa final
    g = final.node_correlation() if hasattr(final, "node_correlation") else grid_kernel(c)
    img_t = conservation(xs, image_distance(w, c, win))
    img_tc = conservation(xs, image_distance(w, c, win, centred=True))
    gra = conservation(xs, graph_distance(w, c, win))
    mem = conservation(xs, expected_distance(img, delta, centred=True))
    # GD* (diferencias de imágenes normalizadas): con la imagen de la tesis y con la pertenencia
    gds_t = conservation(xs, energy_image_distance(intensity(c, win), delta))
    gds_m = conservation(xs, energy_image_distance(img, delta))
    pos = np.searchsorted(idx, ot_idx)
    out_mean = x[comp == OUTLIER].mean(0)
    rep = w[winners[comp == OUTLIER]]
    row = {
        "image_thesis_sum_abs": img_t.sum_abs_diff,
        "image_thesis_spearman": img_t.spearman,
        "image_thesis_centred_spearman": img_tc.spearman,
        "image_thesis_stress": img_t.stress_scaled,
        "image_thesis_centred_stress": img_tc.stress_scaled,
        "graph_sum_abs": gra.sum_abs_diff,
        "graph_stress": gra.stress_scaled,
        "graph_frobenius_scaled": gra.frobenius_scaled,
        "graph_spearman": gra.spearman,
        "image_membership_spearman": mem.spearman,
        "image_membership_stress": mem.stress_scaled,
        "image_gdstar_thesis_spearman": gds_t.spearman,
        "image_gdstar_thesis_stress": gds_t.stress_scaled,
        "image_gdstar_membership_spearman": gds_m.spearman,
        "image_gdstar_membership_stress": gds_m.stress_scaled,
        "image_joint_spearman": conservation(xs, joint_image_distance(img, delta)).spearman,
        "graph_expected_spearman": conservation(
            xs, expected_distance(img, node_cost(w, c, "graph"), centred=True)).spearman,
        "imed_spearman": conservation(xs, imed_distance(img, g)).spearman,
        "wasserstein_spearman": conservation(xs[pos], wasserstein_distance(img[pos], delta)).spearman,
        "outlier_contamination": contamination(winners, comp),
        "outlier_nearest_prototype": float(np.sqrt(((w - out_mean) ** 2).sum(1)).min()),
        "outlier_isolation": float(np.sqrt(((rep - out_mean) ** 2).sum(1)).mean()),
        "outlier_first_layer_contamination": (contamination(first_nodes, comp)
                                              if first_nodes is not None else float("nan")),
    }
    return {k: float(v) for k, v in row.items()}


def one_repetition(args: tuple) -> list[dict]:
    r, a = args
    from bayessom import BayesSOM
    from bayessom.quality import hard_membership

    rng = np.random.default_rng(1000 + r)
    x, comp, strat = simulate(rng)
    out_idx = np.where(comp == OUTLIER)[0]
    idx = np.union1d(rng.choice(x.shape[0], a.sample, replace=False), out_idx[:60])
    ot_idx = np.union1d(rng.choice(idx, a.ot_sample, replace=False), out_idx[:20])

    def bayes():
        return BayesSOM(10, 10, topology=a.topology, n_iter=a.bayes_iter, burn_in=a.bayes_iter // 2,
                        thin=5, warmup_fixed_ell=a.bayes_iter // 5, random_state=r)

    def classic():
        return Classic(topology=a.topology, iters=a.classic_iter, seed=r)

    rows = []
    for name, make in [("classic", classic), ("bayes", bayes)]:
        t = time.time()
        one = make().fit(x)
        win = one.predict(x)
        img = one.predict_proba(x) if hasattr(one, "predict_proba") else hard_membership(win, 100)
        rows.append({"repetition": r, "model": f"{name}_one_layer", "seconds": time.time() - t,
                     **measures(one, x, comp, win, img, idx, ot_idx)})
        t = time.time()
        two = TwoLayer(make).fit(x, strat)
        win = two.predict(x, strat)
        img = two.predict_proba(x, strat) if two.soft else hard_membership(win, 100)
        rows.append({"repetition": r, "model": f"{name}_two_layer", "seconds": time.time() - t,
                     **measures(two, x, comp, win, img, idx, ot_idx, two.first_layer_nodes(x, strat))})
    return rows


def summarise(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k not in ("repetition", "model")]
    out = {}
    for m in MODELS:
        sub = [r for r in rows if r["model"] == m]
        out[m] = {}
        for k in keys:
            v = np.array([r[k] for r in sub], float)
            v = v[~np.isnan(v)]
            if v.size == 0:
                continue
            sd = float(v.std(ddof=1)) if v.size > 1 else None
            half = 1.96 * sd / np.sqrt(v.size) if sd is not None else None
            out[m][k] = {"mean": float(v.mean()), "sd": sd,
                         "ci95": [float(v.mean() - half), float(v.mean() + half)] if half else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--topology", choices=["rectangular", "hexagonal"], default="hexagonal")
    ap.add_argument("--bayes-iter", type=int, default=300)
    ap.add_argument("--classic-iter", type=int, default=20000)
    ap.add_argument("--sample", type=int, default=600)
    ap.add_argument("--ot-sample", type=int, default=200)
    ap.add_argument("--out", default="reports/thesis_ch5.json")
    a = ap.parse_args()
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(one_repetition, [(r, a) for r in range(a.repetitions)]):
            rows.extend(res)
            print(f"repetición {res[0]['repetition'] + 1} lista ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (r["repetition"], MODELS.index(r["model"])))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    report = {
        "repetitions": a.repetitions, "settings": vars(a), "seconds": round(time.time() - t0),
        "summary": summarise(rows),
        "deviations_from_thesis": [
            "datos simulados de nuevo en cada repetición (la tabla 5.3 es una sola ejecución)",
            f"SOM clásico con {a.classic_iter} actualizaciones aleatorias, no 2.000 épocas",
            f"SOM bayesiano con {a.bayes_iter} iteraciones de Gibbs",
        ],
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for m, vals in report["summary"].items():
        print(m, {k: round(v["mean"], 3) for k, v in vals.items()})


if __name__ == "__main__":
    main()
