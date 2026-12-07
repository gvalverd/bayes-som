# Protocolo experimental del artículo nuevo (B17)

> Borrador del 6 de diciembre de 2026, para revisión de Gabriel Valverde, José Mira y
> Beatriz. Se fija **antes de ejecutar** los experimentos de B19. Cualquier cambio después
> de aprobarlo se anota en la sección "Registro de cambios", con fecha y motivo, y los
> resultados se publican salgan como salgan.

## Pregunta

Un SOM de dos capas (un mapa por estrato y un mapa final sobre sus prototipos) debería
representar mejor los grupos pequeños que un único mapa. El diagnóstico del capítulo 5
(`docs/reproduccion-tesis-cap5.md`) muestra dónde falla: **la primera capa aísla el grupo
raro, pero la segunda lo vuelve a mezclar** con los prototipos de un grupo grande parecido.
El artículo estudia cómo combinar las capas para no perder lo que separa la primera, y qué
añade la versión bayesiana: incertidumbre y detección de perfiles nunca vistos.

## Hipótesis

Confirmatorias: se contrastan con el análisis fijado aquí.

- **H1.** En la primera capa, la contaminación de los nodos del grupo raro es menor que en un
  único mapa del mismo tamaño total.
- **H2.** Con la combinación original de la tesis (V1), la contaminación en el mapa final no
  es menor que con un único mapa.
- **H3.** Al menos una variante de la segunda capa (V2-V5) reduce la contaminación en el mapa
  final frente a V1 **sin empeorar** la conservación global más allá del margen de no
  inferioridad.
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
estratos con el grupo raro repartido 0/45/0/45.

Variaciones de un factor cada vez, alrededor de D0:

| Diseño | Factor | Niveles (en negrita, el de D0) |
|---|---|---|
| D1 | Desplazamiento del grupo raro, δ | 0,02 · 0,05 · **0,1** · 0,2 |
| D2 | Tamaño del grupo raro (fracción del total) | **0,5 %** · 1 % · 2 % · 5 % |
| D3 | Reparto por estratos | **compartido con su clon (0/45/0/45)** · solo en un estrato sin su clon · en el mismo estrato que su clon |
| D4 | Número de grupos raros | **1** · 2 · 4 (clones de componentes distintas) |
| D5 | Dimensión (se añaden variables de ruido) | **3** · 10 · 20 |

**D6, factorial pequeño.** D1 × D3 completo (12 configuraciones), porque el diagnóstico
apunta a que el reparto por estratos es lo que decide el resultado y su efecto puede depender
de lo cerca que esté el clon.

## Métodos comparados

Todos con el mismo número total de nodos en el mapa final salvo V2, que lo cambia a propósito.

| Código | Método |
|---|---|
| V0 | Un único mapa (clásico y bayesiano) |
| V1 | Dos capas como en la tesis: prototipos de la primera capa sin ponderar |
| V2 | V1 con mapa final mayor (15 × 15 y 20 × 20) |
| V3 | Pesos de los prototipos en la segunda capa: (a) igual peso total por estrato, (b) proporcional a los puntos que representa cada prototipo, (c) inverso a la densidad, para dar más peso a lo raro |
| V4 | Solo bayesiano: ruido de la segunda capa con prior centrado en la varianza dentro de los nodos de la primera capa (menos ruido) |
| V5 | Etiqueta jerárquica: cada punto se describe por (estrato, nodo de la primera capa, nodo del mapa final), y los nodos de la primera capa que el mapa final representa mal (baja densidad predictiva) se conservan como nodos propios |

Cada variante se aplica al SOM clásico (MiniSom) y al bayesiano (`bayessom`), salvo V4. La
implementación es la tarea B18.

## Medidas

Principales (para H1-H3):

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
  con dos definiciones de la sección 5.3 de la tesis:
  - distancia de imagen **centrada** (se restan los términos propios, porque sin centrar
    d(x, x) no es cero y la medida conserva mal el orden);
  - distancia de grafo como **camino más corto (Dijkstra)** sobre el grafo de vecinos
    ponderado por la distancia entre prototipos.

  Se informa además de la distancia de imagen sin centrar, de la distancia de grafo en el
  árbol de expansión mínima (Kruskal, como sensibilidad), del error de cuantificación, del
  error topográfico y, en los modelos bayesianos, de la imagen bayesiana de `quality`
  (`bayesian_report`: grafo esperado, Wasserstein e IMED). Las sumas de diferencias absolutas de la tesis dependen de la escala y
  del tamaño de muestra, así que solo se dan como referencia.
- **Margen de no inferioridad:** una variante no empeora la conservación global si el límite
  inferior del intervalo al 95 % de la diferencia de Spearman frente a V1 es mayor que −0,02.

Coste: tiempo de ajuste y memoria, con la máquina y las versiones anotadas.

## Repeticiones y análisis estadístico

- **Piloto.** 5 repeticiones de D0 para estimar la variabilidad de las diferencias pareadas
  de M2 y M4. Si con 30 repeticiones no se alcanza una potencia del 80 % para detectar una
  diferencia de 0,05 en M2, se aumenta el número antes de ejecutar el resto. El piloto no
  entra en el análisis.
- **Mínimo de 30 repeticiones** por configuración. Semillas 1 a n, fijadas aquí.
- Para cada medida, configuración y método: media, desviación típica y mediana.
- **Contrastes:** diferencias pareadas frente al método de referencia (V0 para H1 y H2, V1
  para H3), con intervalo bootstrap al 95 % (10.000 remuestreos) y prueba de rangos con
  signo de Wilcoxon. Corrección de Holm dentro de cada hipótesis, por configuración. Tamaño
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
- Medidas: distancia de grafo en el árbol de Kruskal y distancia de imagen sin centrar.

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
- Resultados y código archivados en Zenodo con DOI al enviar el artículo.

## Qué queda fuera

- Reproducir los números exactos de la tabla 5.3 de la tesis (decisión del 6-12-2026).
- Comparar con otros métodos de detección de anomalías salvo como referencia en los datos
  reales (por ejemplo, Isolation Forest), si los coautores lo piden.

## Decisiones pendientes

1. **Medida principal:** M2 (contaminación) o M1 (aislamiento) como medida primaria única.
   Propuesta: M2, porque es la que muestra la pérdida en el diagnóstico.
2. **Margen de no inferioridad** de −0,02 en Spearman.
3. **Revista de destino.** El pull request #32 prepara un esqueleto para Neurocomputing; falta confirmarlo con los coautores.
4. **Autoría del artículo nuevo.** La del paquete ya está aprobada (B07: Valverde y Mira); falta decidir cómo entra Beatriz.
5. **Si la distancia de grafo de la tesis era intencionadamente la del árbol de Kruskal.**
   El protocolo usa Dijkstra como principal y el árbol como sensibilidad.

## Registro de cambios

| Fecha | Cambio | Motivo |
|---|---|---|
| 2026-12-06 | Primer borrador | B17 |
