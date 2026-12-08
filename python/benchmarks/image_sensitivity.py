"""Sensibilidad de la distancia de imagen de la tesis a sus elecciones (tarea B21).

Responde a la pregunta del tribunal (tesis, p. 104): «¿Por qué se hace esta elección?
¿Cuánto depende el resultado final de estas elecciones?». Con los datos del capítulo 5
(``thesis_ch5.simulate``, mismas semillas) se ajustan los cuatro modelos (SOM clásico y
bayesiano, una y dos capas) y se recalcula la conservación con cada combinación de:

- niveles de intensidad: los de la tesis (1, 0,75, 0,5, 0,25), sin fondo (1, 0,75, 0,5, 0),
  más estrechos (1, 0,5, 0,25, 0) y solo el ganador (1, 0, 0, 0);
- α en δ = α · d_D + (1 − α) · GR: 0, 0,25, 0,5, 0,75 y 1;
- forma: GD de la tesis sin centrar, centrada, y GD* (diferencias de imágenes normalizadas,
  ``energy_image_distance``).

Medidas: suma de diferencias absolutas (forma de la tabla 5.3), stress con escala óptima y
Spearman. La pregunta clave es si la diferencia entre dos capas y una cambia de signo según
la elección.

    python benchmarks/image_sensitivity.py --repetitions 10 --workers 10
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from thesis_ch5 import OUTLIER, Classic, TwoLayer, simulate  # noqa: E402

LEVELS = {"tesis": (1.0, 0.75, 0.5, 0.25), "sin_fondo": (1.0, 0.75, 0.5, 0.0),
          "estrecho": (1.0, 0.5, 0.25, 0.0), "ganador": (1.0, 0.0, 0.0, 0.0)}
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FORMS = ("cruda", "centrada", "gdstar")
MODELS = ["classic_one_layer", "classic_two_layer", "bayes_one_layer", "bayes_two_layer"]


def distances(w, c, win, levels, alpha, form):
    from bayessom.quality import delta_matrix, energy_image_distance, image_distance, intensity
    if form == "gdstar":
        img = intensity(c, win, levels)
        return energy_image_distance(img, delta_matrix(w, c, alpha))
    return image_distance(w, c, win, alpha=alpha, centred=form == "centrada", levels=levels)


def one_repetition(args: tuple) -> list[dict]:
    r, a = args
    from bayessom import BayesSOM
    from bayessom.quality import conservation

    rng = np.random.default_rng(1000 + r)
    x, comp, strat = simulate(rng)
    out_idx = np.where(comp == OUTLIER)[0]
    idx = np.union1d(rng.choice(x.shape[0], a.sample, replace=False), out_idx[:60])
    xs = x[idx]

    def bayes():
        return BayesSOM(10, 10, topology=a.topology, n_iter=a.bayes_iter, burn_in=a.bayes_iter // 2,
                        thin=5, warmup_fixed_ell=a.bayes_iter // 5, random_state=r)

    def classic():
        return Classic(topology=a.topology, iters=a.classic_iter, seed=r)

    fitted = {}
    for name, make in [("classic", classic), ("bayes", bayes)]:
        one = make().fit(x)
        fitted[f"{name}_one_layer"] = (one, one.predict(xs))
        two = TwoLayer(make).fit(x, strat)
        fitted[f"{name}_two_layer"] = (two, two.predict(xs, strat[idx]))

    rows = []
    for (lname, levels), alpha, form in itertools.product(LEVELS.items(), ALPHAS, FORMS):
        for model, (m, win) in fitted.items():
            res = conservation(xs, distances(m.weights_mean_, m.coords_, win, levels, alpha, form))
            rows.append({"repetition": r, "model": model, "levels": lname, "alpha": alpha,
                         "form": form, "sum_abs": res.sum_abs_diff,
                         "stress": res.stress_scaled, "spearman": res.spearman})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--topology", choices=["rectangular", "hexagonal"], default="hexagonal")
    ap.add_argument("--bayes-iter", type=int, default=300)
    ap.add_argument("--classic-iter", type=int, default=20000)
    ap.add_argument("--sample", type=int, default=600)
    ap.add_argument("--out", default="reports/image_sensitivity.csv")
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
