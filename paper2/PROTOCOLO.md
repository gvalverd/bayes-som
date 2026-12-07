# Protocolo experimental del artículo nuevo (B17)

> **Aprobado el 7 de diciembre de 2026** por Gabriel Valverde, con la conformidad de José
> Mira, que delega en él (B17). Se fija **antes de ejecutar** los experimentos de B19. Cualquier cambio después
> de aprobarlo se anota en la sección "Registro de cambios", con fecha y motivo, y los
> resultados se publican salgan como salgan.

## Pregunta

Un SOM de dos capas (un mapa por estrato y un mapa final sobre sus prototipos) debería
representar mejor los grupos pequeños que un único mapa. La hipótesis de trabajo es que
**la primera capa aísla el grupo raro, pero la segunda puede volver a mezclarlo** con los
prototipos de un grupo grande parecido. El artículo estudia cómo combinar las capas para no perder lo que separa la primera, y qué
añade la versión bayesiana: incertidumbre y detección de perfiles nunca vistos.

## Hipótesis

Confirmatorias: se contrastan con el análisis fijado aquí.

- **H1.** En la primera capa, el grupo raro está mejor representado que en un único mapa del
  mismo tamaño total: menos contaminación (M2) y mejor aislamiento (M1).
- **H2.** Con la combinación original de la tesis (V1), el grupo raro no está mejor
  representado en el mapa final que con un único mapa (ni en M2 ni en M1).
- **H3.** Al menos una variante de la segunda capa (V2-V6) representa mejor el grupo raro que
  V1 en el mapa final (M2 y M1) **sin empeorar** la conservación global más allá del margen de
  no inferioridad.

M1 y M2 son **coprimarias**: ninguna basta sola. H1 y H3 se consideran apoyadas cuando las dos
van en la dirección esperada y al menos una es significativa después de la corrección de Holm
sobre las dos medidas; H2, cuando ninguna de las dos mejora de forma significativa.
- **H4.** Entrenando sin el grupo raro, la densidad predictiva del SOM bayesiano lo detecta
  mejor (AUC) que el error de cuantificación del SOM clásico.

Exploratorias: se describen, sin contraste formal.

- Cómo cambian los efectos con la distancia al grupo parecido, el tamaño del grupo raro, el
  reparto por estratos y la dimensión.
- Si la versión bayesiana de dos capas mejora la detección frente a la de una capa.
- Coste computacional de cada variante.

## Diseños simulados

Cada repetición genera sus datos con una semilla; todos los métodos se ajustan sobre los
mismos datos (diseño pareado).

**D0, caso base.** El del artículo de 2021 y la tesis (tablas 5.1 y 5.2): seis componentes
gaussianas en el plano z = x con 3.000 puntos cada una, covarianza de la ecuación (8), y un
grupo raro de 90 puntos (0,5 %), clon de la componente 6 desplazado a z = x − 0,1; cuatro
estratos (tabla 5.2) con el grupo raro repartido 0/45/0/45, es decir, en los estratos 2 y 4,
**sin su clon**, que está entero en el estrato 1.

Variaciones de un factor cada vez, alrededor de D0:

| Diseño | Factor | Niveles (en negrita, el de D0) |
|---|---|---|
| D1 | Desplazamiento del grupo raro, δ | 0,02 · 0,05 · **0,1** · 0,2 |
| D2 | Tamaño del grupo raro (fracción del total) | **0,5 %** · 1 % · 2 % · 5 % |
| D3 | Reparto por estratos | **en dos estratos sin su clon (0/45/0/45)** · todo en un estrato sin su clon · en el mismo estrato que su clon (estratos por zona del espacio) · controles: estratos al azar y un solo estrato |
| D4 | Número de grupos raros | **1** · 2 · 4 (clones de componentes distintas) |
| D5 | Dimensión (se añaden variables de ruido) | **3** · 10 · 20 |
| D7 | Ruido en la dirección z − x (varianza) | **0** · 0,002 · 0,008 |

**D6, factorial pequeño.** D1 × los tres repartos de D3 sin los controles (12
configuraciones), porque el reparto por estratos puede decidir el resultado y su efecto puede
depender de lo cerca que esté el clon.

D7 existe porque en D0 la covarianza de (x, y, z) es singular (z = x en todas las
componentes) y el grupo raro se separa justo en la dirección z − x: una variante que
blanquee los datos (V6 b) puede aprovechar esa singularidad. D7 comprueba si su ventaja
resiste cuando esa dirección tiene varianza propia.

## Métodos comparados

Todos con el mismo número total de nodos en el mapa final salvo V2, que lo cambia a propósito.

| Código | Método | En `TwoLayerBayesSOM` |
|---|---|---|
| V0 | Un único mapa (clásico y bayesiano) | `BayesSOM` |
| V1 | Dos capas como en la tesis: prototipos de la primera capa sin ponderar | `weighting="uniform"`, `representation="mean"` |
| V2 | V1 con mapa final mayor (15 × 15 y 20 × 20) | `second={"rows": 15, "cols": 15}` |
| V3 | Pesos de los prototipos en la segunda capa: (a) igual peso total por estrato, (b) proporcional a los puntos que representa cada prototipo, (c) inverso a la densidad, para dar más peso a lo raro | (a) `"stratum"`, (b) pendiente, (c) `"rare"` (∝ 1/√n dentro del estrato) |
| V4 | Solo bayesiano: ruido de la segunda capa con prior centrado en la varianza dentro de los nodos de la primera capa (menos ruido) | `second_noise` |
| V5 | Etiqueta jerárquica: cada punto se describe por (estrato, nodo de la primera capa, nodo del mapa final), y los nodos de la primera capa que el mapa final representa mal (baja densidad predictiva) se conservan como nodos propios | `predict_hierarchical` (falta conservar los nodos mal representados) |
| V6 | Solo bayesiano: qué entra en la segunda capa por cada prototipo, en lugar de su media: (a) muestras de la posterior, (b) la media blanqueada con la covarianza dentro de los nodos (Mahalanobis), (c) la media y la desviación dentro del nodo | `representation=` (a) `"draws"`, (b) `"whiten"`, (c) `"mean_sd"` |

Cada variante se aplica al SOM clásico (MiniSom) y al bayesiano (`bayessom`), salvo V4 y V6.
La implementación es la tarea B18. Con el mismo número de nodos en todos los estratos, V3 (a)
da los mismos pesos que V1.

## Medidas

Coprimarias (para H1-H3):

- **M1, aislamiento.** La medida del artículo de 2021: distancia media entre los
  representantes de los puntos del grupo raro (pesos de su nodo ganador) y el centro del
  grupo raro. Se divide por la distancia entre el centro del grupo raro y el de su clon, para
  que sea comparable entre niveles de δ. Menor es mejor.
- **M2, contaminación.** En los nodos que ganan al menos un punto del grupo raro, proporción
  de puntos de otras componentes, ponderada por el número de puntos. También se informa del
  número de nodos donde el grupo raro es mayoría. Menor es mejor.

Para H4:

- **M3, detección.** AUC de una puntuación de rareza, con el modelo ajustado **sin** el grupo
  raro: menos la densidad predictiva logarítmica (bayesiano) o el error de cuantificación
  (clásico). Se evalúa sobre el grupo raro frente a una muestra de igual tamaño del resto.

De control (no inferioridad):

- **M4, conservación global.** Spearman entre las distancias en los datos y las del mapa,
  con dos definiciones:
  - **GD\*** (`energy_image_distance`), la distancia de imagen de la sección 5.3 corregida:
    diferencias de imágenes normalizadas a suma 1, de modo que d(x, x) = 0. Imagen: la
    pertenencia (en el bayesiano, la de la posterior; en el clásico, 0/1 en el ganador), sin
    niveles de vecindario ni fondo. Coste entre nodos: distancia euclídea entre las
    posiciones del mapa (`node_cost(..., "grid")`), sin los pesos, para no medir el espacio
    original con el espacio original. Con ese coste √GD\* es una métrica entre imágenes.
  - distancia de grafo sobre el grafo de vecinos ponderado por la distancia entre
    prototipos, con **las dos definiciones**: camino más corto (Dijkstra) y camino dentro del
    árbol de expansión mínima (Kruskal), que es la que usó la tesis a propósito.

  Para cada una, además de Spearman: stress-1 con escala óptima (`stress_scaled`), prueba de
  Mantel con 999 permutaciones, el mismo cálculo con un mapa nulo (prototipos permutados) y
  con la distancia entre ganadores en el mapa como referencias, y trustworthiness y
  continuity con k = 10.

  Se informa además de la distancia de imagen de la tesis (niveles 1/0,75/0,5/0,25, sin
  centrar y centrada), del error de cuantificación, del
  error topográfico y, en los modelos bayesianos, de la imagen bayesiana de `quality`
  (`bayesian_report`: grafo esperado, Wasserstein e IMED). Las sumas de diferencias absolutas de la tesis dependen de la escala y
  del tamaño de muestra, así que solo se dan como referencia.
- **Margen de no inferioridad:** una variante no empeora la conservación global si el límite
  inferior del intervalo al 95 % de la diferencia de Spearman (con GD\* y coste `grid`)
  frente a V1 es mayor que −0,02. El margen solo tiene sentido con una medida sin niveles
  elegidos a mano: con la imagen de la tesis, cambiar los niveles mueve la diferencia entre
  una y dos capas más que el propio margen.

Coste: tiempo de ajuste y memoria, con la máquina y las versiones anotadas.

## Repeticiones y análisis estadístico

- **Piloto.** 5 repeticiones de D0 para estimar la variabilidad de las diferencias pareadas
  de M1, M2 y M4. Si con 30 repeticiones no se alcanza una potencia del 80 % para detectar una
  diferencia de 0,05 en M2, se aumenta el número antes de ejecutar el resto. El piloto no
  entra en el análisis.
- **Mínimo de 30 repeticiones** por configuración. Semillas fijadas aquí y distintas de las
  de las líneas experimentales anteriores (1000-1019 y 5000-5019, ver
  `LINEAS-EXPERIMENTALES.md`): datos `default_rng(r)` con r = 1…n; repartos aleatorios de
  estratos `default_rng(3000 + r)`; SOM clásico `random_seed = r`; piloto r = 10000…10004.
- Para cada medida, configuración y método: media, desviación típica y mediana.
- **Contrastes:** diferencias pareadas frente al método de referencia (V0 para H1 y H2, V1
  para H3), con intervalo bootstrap al 95 % (10.000 remuestreos) y prueba de rangos con
  signo de Wilcoxon. Corrección de Holm dentro de cada hipótesis, por configuración, sobre
  las dos medidas coprimarias y, en H3, sobre todas las variantes. Tamaño
  del efecto: mediana de la diferencia y correlación biserial de rangos.
- **H4:** AUC con intervalo de DeLong por repetición, y diferencia pareada de AUC entre
  bayesiano y clásico con el mismo procedimiento.
- **Convergencia del bayesiano:** 4 cadenas en el piloto; R-hat < 1,05 y tamaño efectivo
  > 400 en la log-verosimilitud y en ℓ. Si no se cumple, se aumentan las iteraciones antes
  de B19 y se anota.

## Análisis de sensibilidad

Lo que pidió el revisor de la tesis (página 126), sobre D0 y D3, con 30 repeticiones por
nivel y variando un parámetro cada vez:

- SOM clásico: σ inicial, tasa de aprendizaje, número de épocas (hasta las 2.000 de la tesis).
- Ambos: tamaño de los mapas de la primera capa, topología rectangular o hexagonal, e
  inicialización por componentes principales o aleatoria (sección 5.2.4).
- Bayesiano: rejilla de ℓ, priors e iteraciones y periodo de calentamiento.
- Medidas: distancia de imagen de la tesis con
  otros niveles (sin fondo, más estrechos, solo el ganador), con α de 0 a 1 en
  δ = α · d_D + (1 − α) · GR, y en forma sin centrar, centrada y GD\*; GD\* con los costes
  δ, Manhattan en el mapa y euclídeo en el mapa.

## Datos reales

Secundarios e ilustrativos: no entran en los contrastes confirmatorios. La etiqueta del
grupo raro solo se usa para evaluar, nunca para ajustar. Candidatos, a confirmar licencia y
disponibilidad en B19:

| Conjunto | Estratos | Grupo raro |
|---|---|---|
| Covertype (UCI) | Área natural (4) | Clase Cottonwood/Willow (≈ 0,5 %) |
| NSL-KDD | Protocolo (tcp, udp, icmp) | Ataques U2R y R2L |
| KKBox (WSDM Cup 2018) | Plan de pago o cohorte | Usuarios que pagan sin actividad |

KKBox no se redistribuye: el artículo da el código y los resultados agregados, no los datos.
Se informa de M2, M3 y M4 con 30 submuestras.

## Reproducibilidad

- Código en `python/benchmarks/paper2/`, con un script por diseño y una salida CSV por
  repetición (configuración, método, semilla, medidas, tiempo).
- Versiones fijadas en un archivo de bloqueo; la versión de `bayessom` usada queda en cada CSV.
- Hasta el envío, los resultados se guardan en el repo privado de los artículos, no en
  `bayes-som`, que es público.
- Resultados y código archivados en Zenodo con DOI al enviar el artículo.

## Qué queda fuera

- Reproducir los números exactos de la tabla 5.3 de la tesis (decisión del 6-12-2026).
- Comparar con otros métodos de detección de anomalías salvo como referencia en los datos
  reales (por ejemplo, Isolation Forest), si los coautores lo piden.

## Decisiones

Tomadas el 7 de diciembre de 2026 al aprobar el protocolo:

1. **Medidas principales:** contaminación (M2) y aislamiento (M1) como coprimarias. La
   contaminación no puede ser la única.
2. **Margen de no inferioridad:** −0,02 en Spearman, con GD\* y coste `grid`.
3. **Autoría del artículo nuevo:** Gabriel Valverde y José Mira. Beatriz González-Pérez queda
   fuera por ahora.
4. **Distancia de grafo:** la tesis usó el árbol de Kruskal a propósito. Se usan las dos,
   Dijkstra y Kruskal, en M4.

Pendiente:

5. **Revista de destino.** El esqueleto del pull request #32 es para Neurocomputing; falta
   confirmarlo.

## Registro de cambios

| Fecha | Cambio | Motivo |
|---|---|---|
| 2026-12-06 | Primer borrador | B17 |
| 2026-12-07 | D0 corregido (el grupo raro está en los estratos 2 y 4, sin su clon); D3 con los controles de estratos al azar y un solo estrato; D7 (ruido en z − x) | Lectura de la tabla 5.2 y de la singularidad de la covarianza |
| 2026-12-07 | V6 (representación del prototipo en la segunda capa) y H3 ampliada a V2-V6. **Se añadió después de ver ejecuciones exploratorias** de B18 (20 repeticiones de D0, semillas 1000-1019) | Transparencia: H3 deja de ser ciega para V6 |
| 2026-12-07 | M4 con GD\* (pertenencia sin fondo, coste euclídeo en el mapa), stress con escala óptima, Mantel, mapa nulo, referencia y trustworthiness/continuity; la imagen de la tesis pasa a sensibilidad | La imagen de la tesis sin centrar no es cero en la diagonal y su resultado depende de los niveles (B21) |
| 2026-12-07 | Ejecuciones anteriores a la aprobación (reproducción del capítulo 5, variantes de la segunda capa, sensibilidad de la distancia de imagen y de los estratos, aislamiento por estratos, ruido en z − x): se registran como **líneas experimentales propias** (E1-E6), con sus condiciones, datos, semillas y resultados, en `LINEAS-EXPERIMENTALES.md` | No contrastan H1-H4; las ejecuciones confirmatorias usan semillas distintas |
| 2026-12-07 | El artículo A presenta las líneas E2 y E4-E6 como fase de descubrimiento y B19 como fase confirmatoria. E1 y E3 van a un segundo artículo sobre las medidas de conservación (BS-09), con protocolo propio | Dos preguntas distintas, dos artículos |
| 2026-12-07 | Aprobación (Gabriel Valverde, con la conformidad de José Mira). M1 y M2 coprimarias; distancia de grafo con Dijkstra y Kruskal; Beatriz fuera por ahora; semillas de B19 fijadas | Decisiones al aprobar |
