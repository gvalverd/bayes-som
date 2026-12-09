# Cambios

## Sin publicar

- Camino a JOSS (BS-10, B27-B32): `docs/joss.md` con las puertas previas y el calendario
  (envío no antes del 7 de junio de 2027), `CONTRIBUTING.md` y plantillas de issues.
- `paper/paper.md`: título más corto, `kohonen` y `ugtm` en el estado del campo, párrafo de
  construir frente a contribuir, impacto con evidencias concretas y publicaciones
  relacionadas; DOI de Valverde et al. (2021).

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
