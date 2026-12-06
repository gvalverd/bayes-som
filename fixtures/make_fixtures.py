"""Datos compartidos y valores de referencia de Python para la prueba de paridad de Scala.

    python fixtures/make_fixtures.py

Escribe fixtures/mixture.csv (x1, x2, x3, label) y fixtures/expected_python.txt. Las dos
versiones no producen las mismas muestras (generadores distintos): se compara la calidad
del resultado (pureza y conservación de la topología), no los números exactos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from bayessom import BayesSOM

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(1)
    centres = np.array([[0, 0, 0], [6, 0, 0], [0, 6, 0], [6, 6, 3]], float)
    lab = rng.integers(0, 4, 600)
    x = centres[lab] + rng.normal(0, 0.6, (600, 3))
    np.savetxt(HERE / "mixture.csv", np.column_stack([x, lab]), delimiter=",",
               header="x1,x2,x3,label", comments="", fmt=["%.6f"] * 3 + ["%d"])
    som = BayesSOM(6, 6, n_iter=200, burn_in=100, thin=4, warmup_fixed_ell=40, random_state=3).fit(x)
    node = som.predict(x)
    purity = np.mean([np.bincount(lab[node == k]).max() / (node == k).sum() for k in np.unique(node)])
    (HERE / "expected_python.txt").write_text(
        f"purity={purity:.4f}\ntopology_preservation={som.topology_preservation():.4f}\n"
        f"ell_median={np.median(som.ell_posterior_):.4f}\n", encoding="utf-8")
    print((HERE / "expected_python.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
