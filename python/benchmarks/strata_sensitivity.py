"""Sensibilidad a los estratos, al ruido en z − x y a la medida de conservación.

Línea experimental E6 (``paper2/LINEAS-EXPERIMENTALES.md`` del repo privado bayes-som-paper). No contrasta las
hipótesis del protocolo: las ejecuciones confirmatorias (B19) usan semillas nuevas.

Con los datos del capítulo 5 (``thesis_ch5.simulate``, mismas semillas) se cambia el reparto
en estratos de los modelos de dos capas y, opcionalmente, se añade ruido en la dirección
z − x, en la que el grupo raro se separa y la covarianza de los datos es singular. Diseños
de estratos:

- ``tesis``: tabla 5.2 (el grupo raro en los estratos 2 y 4, sin su clon);
- ``aleatorio``: cada punto a uno de los 4 estratos al azar (estratos sin información);
- ``alineado``: estratos por zona del espacio (componentes {0, 5} | {1, 2} | {3} | {4}) y el
  grupo raro con la componente 5, su clon;
- ``outlier_junto``: la tabla 5.2 pero con todo el grupo raro en el segundo estrato
  (índice 1 en el código), sin su clon;
- ``uno``: un solo estrato (la segunda capa resume los prototipos de un único mapa).

Modelos: SOM clásico (MiniSom) de una y dos capas, ``BayesSOM`` de una capa y
``TwoLayerBayesSOM`` de dos capas con la media del prototipo (``bayes_two_layer``) y con la
media blanqueada por la covarianza dentro de los nodos (``bayes_two_layer_whiten``, la V6 b
del protocolo); las dos comparten la primera capa.

Medidas de conservación (Spearman y stress con escala óptima):

- imagen de la tesis (niveles 1/0,75/0,5/0,25, α = 0,5), sin centrar y con GD*;
- GD* con la pertenencia sin fondo y costes δ, Manhattan en el mapa y euclídeo en el mapa;
- grafo: camino más corto (Dijkstra) y árbol de expansión mínima (Kruskal) entre ganadores,
  y en los modelos con pertenencia blanda, el grafo esperado (centrado).

    python benchmarks/strata_sensitivity.py --repetitions 20 --workers 10
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from thesis_ch5 import OUTLIER, Classic, TwoLayer, contamination, simulate  # noqa: E402

DESIGNS = ["tesis", "aleatorio", "alineado", "outlier_junto", "uno"]
ALIGNED = np.array([0, 1, 1, 2, 3, 0, 0])      # componente -> estrato
# varianza del ruido en z − x -> diseños de estratos que se ejecutan con ella
CONFIGS = {0.0: DESIGNS, 0.002: ["tesis", "aleatorio", "uno"], 0.008: ["tesis", "aleatorio", "uno"]}


def strata_design(name: str, comp: np.ndarray, thesis: np.ndarray, rng) -> np.ndarray:
    if name == "tesis":
        return thesis
    if name == "aleatorio":
        return rng.integers(0, 4, comp.size)
    if name == "alineado":
        return ALIGNED[comp]
    if name == "outlier_junto":
        return np.where(comp == OUTLIER, 1, thesis)
    if name == "uno":
        return np.zeros(comp.size, int)
    raise ValueError(name)


def evaluate(model, xs, win, proba) -> list[dict]:
    from bayessom.quality import (
        conservation,
        energy_image_distance,
        expected_distance,
        graph_distance,
        hard_membership,
        image_distance,
        intensity,
        node_cost,
    )
    w, c = model.weights_mean_, model.coords_
    delta = node_cost(w, c, "delta")
    img = proba if proba is not None else hard_membership(win, w.shape[0])
    cases = {
        ("tesis_cruda", "delta"): image_distance(w, c, win),
        ("tesis_gdstar", "delta"): energy_image_distance(intensity(c, win), delta),
        ("pertenencia", "delta"): energy_image_distance(img, delta),
        ("pertenencia", "map"): energy_image_distance(img, node_cost(w, c, "map")),
        ("pertenencia", "grid"): energy_image_distance(img, node_cost(w, c, "grid")),
        ("grafo", "dijkstra"): graph_distance(w, c, win),
        ("grafo", "kruskal"): graph_distance(w, c, win, path="mst"),
    }
    if proba is not None:
        cases[("grafo_esperado", "dijkstra")] = expected_distance(img, node_cost(w, c, "graph"),
                                                                  centred=True)
    rows = []
    for (image, cost), d in cases.items():
        res = conservation(xs, d)
        rows.append({"image": image, "cost": cost, "sum_abs": res.sum_abs_diff,
                     "stress": res.stress_scaled, "spearman": res.spearman})
    return rows


def one_repetition(args: tuple) -> list[dict]:
    r, a = args
    from bayessom import BayesSOM, TwoLayerBayesSOM

    rng = np.random.default_rng(1000 + r)
    x0, comp, thesis = simulate(rng)
    out_idx = np.where(comp == OUTLIER)[0]
    idx = np.union1d(rng.choice(x0.shape[0], a.sample, replace=False), out_idx[:60])
    gibbs = {"n_iter": a.bayes_iter, "burn_in": a.bayes_iter // 2, "thin": 5,
             "warmup_fixed_ell": a.bayes_iter // 5, "topology": a.topology, "random_state": r}

    def classic():
        return Classic(topology=a.topology, iters=a.classic_iter, seed=r)

    rows = []
    for noise, designs in CONFIGS.items():
        x = x0.copy()
        if noise > 0:
            x[:, 2] += np.random.default_rng(7000 + r).normal(0.0, np.sqrt(noise), x.shape[0])
        xs = x[idx]
        rng_s = np.random.default_rng(5000 + r)     # mismo reparto al azar en cada nivel de ruido

        def add(design, model_name, model, win_all, proba_all, noise=noise, xs=xs):
            base = {"repetition": r, "zx_noise": noise, "design": design, "model": model_name,
                    "contamination": contamination(win_all, comp)}
            proba = proba_all[idx] if proba_all is not None else None
            for row in evaluate(model, xs, win_all[idx], proba):
                rows.append({**base, **row})

        one = classic().fit(x)
        add("-", "classic_one_layer", one, one.predict(x), None)
        one = BayesSOM(10, 10, **gibbs).fit(x)
        add("-", "bayes_one_layer", one, one.predict(x), one.predict_proba(x))
        for design in DESIGNS:
            strat = strata_design(design, comp, thesis, rng_s)   # se sortea siempre: mismo rng
            if design not in designs:
                continue
            two = TwoLayer(classic).fit(x, strat)
            add(design, "classic_two_layer", two, two.predict(x, strat), None)
            two = TwoLayerBayesSOM(first={"rows": 10, "cols": 10, **gibbs},
                                   second={"rows": 10, "cols": 10, **gibbs}).fit(x, strat)
            for name, model in [("bayes_two_layer", two),
                                ("bayes_two_layer_whiten", two.refit_second(representation="whiten"))]:
                proba = model.predict_proba(x, strat)
                add(design, name, model, proba.argmax(1), proba)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--topology", choices=["rectangular", "hexagonal"], default="hexagonal")
    ap.add_argument("--bayes-iter", type=int, default=300)
    ap.add_argument("--classic-iter", type=int, default=20000)
    ap.add_argument("--sample", type=int, default=600)
    ap.add_argument("--out", default="reports/strata_sensitivity.csv")
    a = ap.parse_args()
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(one_repetition, [(r, a) for r in range(a.repetitions)]):
            rows.extend(res)
            print(f"repetición {res[0]['repetition'] + 1} lista ({time.time() - t0:.0f} s)", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} filas en {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
