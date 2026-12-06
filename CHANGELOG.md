# Cambios

## Sin publicar

- Licencia dual MIT o GPL-3.0 o posterior; autores Gabriel Antonio Valverde Castilla y
  José Manuel Mira McWilliams, con ORCID.
- `bayessom.quality`: imagen de pertenencia (variantes a y b, grafo esperado, Wasserstein con
  divergencia de Sinkhorn, IMED con C(ℓ̂)) y `bayesian_report`.
- `benchmarks/thesis_ch5.py` (B06): 20 repeticiones en paralelo, rejilla hexagonal, todas
  las medidas y la representación del outlier por capas; cuaderno
  `notebooks/thesis_ch5.ipynb` con tabla, comparaciones pareadas y figuras. Resultados en
  `docs/reproduccion-tesis-cap5.md`.
- Scala (B13): `Quality.scala` con las mismas medidas y paridad numérica con Python
  (`fixtures/quality_expected.json`); compila con JDK 17 y pasan 19 pruebas.
- `papers/`: esqueletos en LaTeX para The R Journal, Applied Category Theory (EPTCS) y
  Neurocomputing.

## 0.2.0 (6 de diciembre de 2026, sin publicar)

- `bayessom.quality`: distancias de imagen y de grafo de la tesis (sección 5.3) para medir
  la conservación del espacio métrico, con el ejemplo de juguete de la tesis como prueba.
  Ambigüedades del texto resueltas y configurables: camino más corto frente a árbol de
  Kruskal, norma de comparación de matrices, versión centrada de la distancia de imagen.
- `benchmarks/thesis_ch5.py`: reproducción del experimento del capítulo 5 (tablas 5.1 a
  5.3) con repeticiones, SOM clásico (MiniSom) y bayesiano, una y dos capas. Primeros
  resultados en `docs/reproduccion-tesis-cap5.md`.
- Documentos para publicar: `paper/paper.md` y `paper/paper.bib` (formato JOSS),
  `CITATION.cff`.

## 0.1.0 (6 de diciembre de 2026, sin publicar)

- SOM bayesiano de una capa (`BayesSOM`) y de dos capas por estratos (`TwoLayerBayesSOM`)
  en Python: Gibbs con estadísticos suficientes, pertenencia blanda, escala de vecindad
  estimada, densidad predictiva y regla de perfil poco conocido, `node_correlation()`.
- Versión Scala/Spark con la misma inferencia, sin compilar todavía (tarea B04).
