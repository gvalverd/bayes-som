# Cambios

## Sin publicar

- `bayessom.datasets` (B23): `make_subscription_panel` genera un panel sintético de
  suscripciones con la estructura de KKBox (estratos por tipo de plan, un 2 % de inactivos
  que pagan, perfiles nuevos opcionales) y efectos plantados conocidos, solo con NumPy;
  `load_kkbox` construye el mismo panel con los ficheros de KKBox que tenga el usuario
  (pandas, extra `datasets`), sin incluir ni descargar datos. Los parámetros por defecto
  son ilustrativos, no estimados de KKBox.
- Tutorial de la web (B30): análisis completo del panel sintético (segmentos, grupo de
  riesgo, perfiles nuevos, baja por segmento con la correlación entre nodos como prior);
  la CI ejecuta su código.
- Mensajes de error en inglés en Python y en Scala.
- Documentación (B33): `README.md` en inglés y extenso (el anterior pasa a `README.es.md`),
  copiado en `python/README.md` para PyPI; docstrings en formato numpydoc, en inglés, para
  toda la API pública (`help()` y la referencia de la web); sitio con MkDocs Material y
  mkdocstrings (`mkdocs.yml`, `docs/`), publicado en GitHub Pages por `docs.yml`. La CI
  prueba los ejemplos de los docstrings y del README y construye el sitio con `--strict`;
  Python 3.10 y 3.13. Extra `docs` y URLs de documentación en `pyproject.toml`.
- Licencia dual MIT o GPL-3.0 o posterior; autores Gabriel Antonio Valverde Castilla y
  José Manuel Mira McWilliams, con ORCID.
- `bayessom.quality`: imagen de pertenencia (variantes a y b, grafo esperado, Wasserstein con
  divergencia de Sinkhorn, IMED con C(ℓ̂)) y `bayesian_report`.
- `benchmarks/thesis_ch5.py` (B06): 20 repeticiones en paralelo, rejilla hexagonal, todas
  las medidas y la representación del outlier por capas. Los resultados, el cuaderno y las
  figuras se guardan en el repo privado de los artículos hasta su publicación.
- Scala (B13): `Quality.scala` con las mismas medidas y paridad numérica con Python
  (`fixtures/quality_expected.json`); compila con JDK 17 y pasan 19 pruebas.
- `TwoLayerBayesSOM` (B18): variantes de la segunda capa (mapa mayor, pesos `stratum`,
  `uniform` o `rare`, prior de ruido bajo, etiqueta jerárquica y prototipo como media y
  desviación con `representation="draws"`, `"whiten"` o `"mean_sd"`); `refit_second`
  reajusta solo la segunda capa. Benchmark en `benchmarks/two_layer_variants.py`.
- `conservation`: stress-1 con escala óptima (`stress_scaled`), que no depende de la escala
  de la distancia del mapa; también en Scala.
- `energy_image_distance` (GD*): distancia de imagen corregida, con las diferencias de las
  imágenes normalizadas en lugar de las imágenes; GD*(A, A) = 0 y √GD* es una métrica entre
  imágenes. Medidas `image_gdstar_*` en `thesis_ch5.py` y sensibilidad de la distancia de
  imagen a niveles, α y forma en `benchmarks/image_sensitivity.py` (B21), y a los estratos
  con la imagen bayesiana sin fondo en `benchmarks/strata_sensitivity.py`.
- `node_cost(..., "grid")`: coste euclídeo entre posiciones del mapa, sin los pesos
  (β = 0); con él √GD* es una métrica entre imágenes.
- Los resultados de los benchmarks del capítulo 5 (`python/reports/`) no se versionan aquí:
  están en `.gitignore` y se guardan en el repo privado de los artículos.
- `papers/rjournal/`: esqueleto en LaTeX para The R Journal. Los demás artículos están en
  el repo privado de los artículos.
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
  5.3) con repeticiones, SOM clásico (MiniSom) y bayesiano, una y dos capas.
- Documentos para publicar: `paper/paper.md` y `paper/paper.bib` (formato JOSS),
  `CITATION.cff`.

## 0.1.0 (6 de diciembre de 2026, sin publicar)

- SOM bayesiano de una capa (`BayesSOM`) y de dos capas por estratos (`TwoLayerBayesSOM`)
  en Python: Gibbs con estadísticos suficientes, pertenencia blanda, escala de vecindad
  estimada, densidad predictiva y regla de perfil poco conocido, `node_correlation()`.
- Versión Scala/Spark con la misma inferencia, sin compilar todavía (tarea B04).
