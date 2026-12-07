"""Sensibilidad a los estratos y comparación con la imagen bayesiana sin fondo (B19, B21).

Con los datos del capítulo 5 (``thesis_ch5.simulate``, mismas semillas) se cambia solo el
reparto en estratos y se reajustan los modelos de dos capas (los de una capa no dependen de
los estratos). Diseños:

- ``tesis``: tabla 5.2;
- ``aleatorio``: cada punto a uno de los 4 estratos al azar (estratos sin información);
- ``alineado``: estratos por zona del espacio (componentes {0, 5} | {1, 2} | {3} | {4}) y el
  outlier con la componente 5, cuya media comparte;
- ``outlier_junto``: la tabla 5.2 pero con todo el outlier en el estrato 1;
- ``uno``: un solo estrato (la segunda capa resume los prototipos de un único mapa).

Imágenes y costes:

- ``tesis_cruda``: GD de la tesis sin centrar, niveles 1/0,75/0,5/0,25, α = 0,5 (tabla 5.3);
- ``tesis_gdstar``: GD* con la misma imagen y el mismo δ;
- ``pertenencia`` con GD* y tres costes: ``delta`` (α = 0,5), ``map`` (Manhattan, β = 0) y
  ``grid`` (euclídea en el mapa, β = 0). Sin fondo: en el bayesiano la pertenencia de la
  posterior; en el clásico, la imagen 0/1 del ganador.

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
    }
    rows = []
    for (image, cost), d in cases.items():
        res = conservation(xs, d)
        rows.append({"image": image, "cost": cost, "sum_abs": res.sum_abs_diff,
                     "stress": res.stress_scaled, "spearman": res.spearman})
    return rows


def one_repetition(args: tuple) -> list[dict]:
    r, a = args
    from bayessom import BayesSOM

    rng = np.random.default_rng(1000 + r)
    x, comp, thesis = simulate(rng)
    out_idx = np.where(comp == OUTLIER)[0]
    idx = np.union1d(rng.choice(x.shape[0], a.sample, replace=False), out_idx[:60])
    xs = x[idx]
    rng_s = np.random.default_rng(5000 + r)

    def bayes():
        return BayesSOM(10, 10, topology=a.topology, n_iter=a.bayes_iter, burn_in=a.bayes_iter // 2,
                        thin=5, warmup_fixed_ell=a.bayes_iter // 5, random_state=r)

    def classic():
        return Classic(topology=a.topology, iters=a.classic_iter, seed=r)

    rows = []

    def add(design, model_name, model, win_all, proba_all):
        base = {"repetition": r, "design": design, "model": model_name,
                "contamination": contamination(win_all, comp)}
        proba = proba_all[idx] if proba_all is not None else None
        for row in evaluate(model, xs, win_all[idx], proba):
            rows.append({**base, **row})

    for name, make in [("classic", classic), ("bayes", bayes)]:
        one = make().fit(x)
        proba = one.predict_proba(x) if hasattr(one, "predict_proba") else None
        add("-", f"{name}_one_layer", one, one.predict(x), proba)
        for design in DESIGNS:
            strat = strata_design(design, comp, thesis, rng_s)
            two = TwoLayer(make).fit(x, strat)
            proba = two.predict_proba(x, strat) if two.soft else None
            add(design, f"{name}_two_layer", two, two.predict(x, strat), proba)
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
