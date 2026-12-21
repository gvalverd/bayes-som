"""Variantes de la segunda capa del SOM bayesiano de dos capas (tarea B18).

Mismos datos y medidas que ``thesis_ch5.py`` (capítulo 5 de la tesis). En cada repetición
se ajusta una vez la primera capa (un mapa de 10 × 10 por estrato) con
``TwoLayerBayesSOM`` y se reajusta solo la segunda con cada variante:

- ``base``: mapa final de 10 × 10, prototipos como puntos, cada estrato con el mismo peso;
- ``v1_map15``: mapa final de 15 × 15;
- ``v2_uniform`` y ``v2_rare``: cada prototipo pesa 1, o más peso a los nodos con pocos puntos;
- ``v3_low_noise``: prior informativo de τ² en el mapa final, centrado en 0,01;
- ``v5_draws``: cada prototipo entra con 10 muestras de su posterior (media y desviación);
- ``v5_whiten``: métrica de Mahalanobis de la dispersión de los puntos alrededor de su
  prototipo;
- ``v5_mean_sd``: prototipo y desviación típica de sus puntos por dimensión;
- ``v1_v5_whiten``: las dos anteriores que más prometen juntas.

La V4 (etiqueta jerárquica estrato, nodo 1, nodo 2) se mide en todas como
``outlier_contamination_hierarchical``. En este diseño el outlier está en los estratos 1 y
3 y su clon en el 0, así que la etiqueta jerárquica lo separa por construcción: es una cota
de referencia, no una mejora del mapa final.

También se ajusta el SOM bayesiano de una capa (10 × 10) para las comparaciones pareadas.

    python benchmarks/two_layer_variants.py --repetitions 20 --workers 10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from thesis_ch5 import OUTLIER, contamination, measures, simulate, summarise  # noqa: E402

VARIANTS = {
    "base": {},
    "v1_map15": {"second": {"rows": 15, "cols": 15}},
    "v2_uniform": {"weighting": "uniform"},
    "v2_rare": {"weighting": "rare"},
    "v3_low_noise": {"second_noise": 0.01},
    "v5_draws": {"representation": "draws", "n_draws": 10},
    "v5_whiten": {"representation": "whiten"},
    "v5_mean_sd": {"representation": "mean_sd"},
    "v1_v5_whiten": {"second": {"rows": 15, "cols": 15}, "representation": "whiten"},
}
MODELS = ["bayes_one_layer", *VARIANTS]


def one_repetition(args: tuple) -> list[dict]:
    r, a = args
    from bayessom import BayesSOM, TwoLayerBayesSOM

    rng = np.random.default_rng(1000 + r)            # mismas semillas que thesis_ch5.py
    x, comp, strat = simulate(rng)
    out_idx = np.where(comp == OUTLIER)[0]
    idx = np.union1d(rng.choice(x.shape[0], a.sample, replace=False), out_idx[:60])
    ot_idx = np.union1d(rng.choice(idx, a.ot_sample, replace=False), out_idx[:20])
    gibbs = {"n_iter": a.bayes_iter, "burn_in": a.bayes_iter // 2, "thin": 5,
             "warmup_fixed_ell": a.bayes_iter // 5, "topology": a.topology, "random_state": r}

    rows = []
    t = time.time()
    one = BayesSOM(10, 10, **gibbs).fit(x)
    win = one.predict(x)
    rows.append({"repetition": r, "model": "bayes_one_layer", "seconds": time.time() - t,
                 **measures(one, x, comp, win, one.predict_proba(x), idx, ot_idx),
                 "outlier_contamination_hierarchical": float("nan")})

    t = time.time()
    base = TwoLayerBayesSOM(first={"rows": 10, "cols": 10, **gibbs},
                            second={"rows": 10, "cols": 10, **gibbs}).fit(x, strat)
    t_first = time.time() - t
    node1 = strat * 10_000 + base.first_layer_nodes(x, strat)
    for name, options in VARIANTS.items():
        t = time.time()
        model = base.refit_second(**options) if options else base
        img = model.predict_proba(x, strat)
        win = img.argmax(1)
        hier = node1 * 1_000 + win                   # (estrato, nodo 1, nodo 2) en un entero
        rows.append({"repetition": r, "model": name, "seconds": t_first + time.time() - t,
                     **measures(model, x, comp, win, img, idx, ot_idx, node1),
                     "outlier_contamination_hierarchical": contamination(hier, comp)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--topology", choices=["rectangular", "hexagonal"], default="hexagonal")
    ap.add_argument("--bayes-iter", type=int, default=300)
    ap.add_argument("--sample", type=int, default=600)
    ap.add_argument("--ot-sample", type=int, default=200)
    ap.add_argument("--out", default="reports/two_layer_variants.json")
    a = ap.parse_args()
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(one_repetition, [(r, a) for r in range(a.repetitions)]):
            rows.extend(res)
            print(f"repetición {res[0]['repetition'] + 1} lista ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda row: (row["repetition"], MODELS.index(row["model"])))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    import thesis_ch5
    thesis_ch5.MODELS = MODELS                       # summarise recorre esta lista
    report = {"repetitions": a.repetitions, "settings": vars(a), "variants": VARIANTS,
              "seconds": round(time.time() - t0), "summary": summarise(rows)}
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    keys = ["outlier_contamination", "outlier_isolation", "outlier_contamination_hierarchical",
            "graph_stress", "image_thesis_centred_stress", "image_membership_spearman"]
    for m, vals in report["summary"].items():
        print(f"{m:16s}", {k: round(vals[k]["mean"], 3) for k in keys if k in vals})


if __name__ == "__main__":
    main()
