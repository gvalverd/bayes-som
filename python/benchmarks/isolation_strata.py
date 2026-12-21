"""¿La mejora del aislamiento del outlier con dos capas viene de los estratos?

Línea experimental E5 (``paper2/LINEAS-EXPERIMENTALES.md`` del repo privado bayes-som-paper). No contrasta las
hipótesis del protocolo: las ejecuciones confirmatorias (B19) usan semillas nuevas.

SOM clásico (MiniSom), datos del capítulo 5 (``thesis_ch5.simulate``, mismas semillas).
Para una capa y para dos capas con cada reparto de ``strata_sensitivity.DESIGNS`` se miden
las medidas del outlier del artículo de 2021 y de ``thesis_ch5.measures``:

- aislamiento: distancia media entre los pesos del ganador de cada punto del outlier y el
  centro del outlier (menor es mejor);
- prototipo más cercano: distancia del prototipo más próximo al centro del outlier;
- contaminación: proporción de puntos de otras componentes en los nodos del outlier.

Con ``aleatorio`` (estratos sin información) y ``uno`` (un solo estrato), una mejora que
se mantenga se debe a la estructura de dos capas y no al conocimiento previo.

    python benchmarks/isolation_strata.py --repetitions 20 --workers 2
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
from strata_sensitivity import DESIGNS, strata_design  # noqa: E402
from thesis_ch5 import OUTLIER, Classic, TwoLayer, contamination, simulate  # noqa: E402


def outlier_measures(w, winners, x, comp) -> dict:
    centre = x[comp == OUTLIER].mean(0)
    rep = w[winners[comp == OUTLIER]]
    return {"isolation": float(np.sqrt(((rep - centre) ** 2).sum(1)).mean()),
            "nearest_prototype": float(np.sqrt(((w - centre) ** 2).sum(1)).min()),
            "contamination": contamination(winners, comp)}


def one_repetition(args: tuple) -> list[dict]:
    r, a = args
    rng = np.random.default_rng(1000 + r)
    x, comp, thesis = simulate(rng)
    rng_s = np.random.default_rng(5000 + r)      # mismos repartos que strata_sensitivity.py

    def classic():
        return Classic(topology=a.topology, iters=a.classic_iter, seed=r)

    one = classic().fit(x)
    rows = [{"repetition": r, "design": "-", "model": "classic_one_layer",
             **outlier_measures(one.weights_mean_, one.predict(x), x, comp)}]
    for design in DESIGNS:
        strat = strata_design(design, comp, thesis, rng_s)
        two = TwoLayer(classic).fit(x, strat)
        rows.append({"repetition": r, "design": design, "model": "classic_two_layer",
                     **outlier_measures(two.weights_mean_, two.predict(x, strat), x, comp)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--topology", choices=["rectangular", "hexagonal"], default="hexagonal")
    ap.add_argument("--classic-iter", type=int, default=20000)
    ap.add_argument("--out", default="reports/isolation_strata.csv")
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
