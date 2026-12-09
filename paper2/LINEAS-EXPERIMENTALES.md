# Líneas experimentales anteriores a la aprobación del protocolo

> Registro del 7 de diciembre de 2026. Estas ejecuciones se hicieron **antes** de aprobar el
> protocolo (B17). No son un piloto ni descartes: son **líneas experimentales propias**, con
> su pregunta y sus resultados, que pueden dar lugar a otros apartados o artículos (la
> reproducción del capítulo 5, las correcciones del tribunal o la nota sobre la distancia
> de imagen). Lo que **no** hacen es contrastar las hipótesis H1-H4 del protocolo: para eso
> están las ejecuciones confirmatorias de B19, con semillas nuevas (ver "Separación de las
> semillas").

## A qué artículo va cada línea

Decisión del 7-12-2026: dos artículos, porque responden a preguntas distintas.

| Línea | Artículo | Papel |
|---|---|---|
| E1, reproducción del capítulo 5 | B, medidas de conservación (BS-09) | Caso de estudio: la conclusión de la tabla 5.3 cambia según cómo se mida |
| E2, variantes de la segunda capa | A, modelo (BS-07, este protocolo) | Fase de descubrimiento: de dónde salen V2-V6 |
| E3, sensibilidad de la distancia de imagen | B | Resultado central, que se repite con semillas nuevas (B25) |
| E4, sensibilidad a los estratos | A | Fase de descubrimiento: el papel de los estratos (D3) |
| E5, aislamiento según los estratos | A | Fase de descubrimiento: si la mejora viene de las dos capas o de los estratos |
| E6, ruido en z − x | A | Fase de descubrimiento: de dónde sale D7 y la ventaja de V6b |

En el artículo A, las líneas E2 y E4-E6 se presentan como **fase de descubrimiento** y B19
como **fase confirmatoria**, con semillas distintas. El artículo B tiene su propio protocolo
(B24).

## Condiciones comunes

Salvo que la línea diga otra cosa:

| Elemento | Valor |
|---|---|
| Datos | Simulados con `thesis_ch5.simulate` (tablas 5.1 y 5.2 de la tesis, diseño del artículo de 2021): seis componentes gaussianas en el plano z = x con 3.000 puntos cada una y un grupo raro de 90 puntos, clon de la componente 6 desplazado a z = x − 0,1; covarianza (x, y) = [[0,008, 0,0064], [0,0064, 0,008]]. 18.090 puntos en total |
| Estratos | Cuatro, tabla 5.2 de la tesis. El grupo raro está repartido 45 + 45 en los estratos 2 y 4, donde no está su clon |
| Repeticiones | 20. Los datos se simulan de nuevo en cada una |
| Semillas | Datos: `default_rng(1000 + r)`, r = 0…19. Repartos aleatorios de estratos: `default_rng(5000 + r)`. SOM clásico: `random_seed = r` |
| Mapas | 10 × 10, rejilla hexagonal. En dos capas: un mapa por estrato y uno final de 10 × 10 sobre sus prototipos |
| SOM clásico | MiniSom, σ = 0,5, tasa 0,05, 20.000 iteraciones, inicialización por componentes principales |
| SOM bayesiano | `bayessom` 0.2, 300 iteraciones de Gibbs |
| Muestra para medir la conservación | 600 puntos más 60 del grupo raro. Para Wasserstein, 200 más 20 |
| Código | Repositorio `gvalverd/bayes-som`, carpeta `python/benchmarks/` |
| Resultados | Repositorio privado `gvalverd/bayes-som-paper`, carpeta `python/reports/`. En `bayes-som` esa carpeta está en `.gitignore` |

## Líneas

### E1. Reproducción del capítulo 5 con repeticiones (B06)

- **Pregunta:** ¿se mantiene con 20 repeticiones la conclusión de la tabla 5.3 (dos capas frente a una, SOM clásico y bayesiano)?
- **Modelos:** SOM clásico y bayesiano, de una y de dos capas.
- **Medidas:**
  - conservación con la distancia de imagen y la de grafo de la tesis (suma de diferencias, Frobenius reescalado, stress con escala óptima y Spearman);
  - imagen bayesiana: variantes (a) y (b), grafo esperado, Wasserstein e IMED;
  - representación del grupo raro: contaminación en la primera capa y en el mapa final, aislamiento del artículo de 2021 y prototipo más cercano.
- **Script y versión:** `thesis_ch5.py`, commit `d17be1a` (6-12-2026, 23:48).
- **Resultados:** `thesis_ch5.json` y `thesis_ch5.csv` (80 filas: 20 repeticiones × 4 modelos). El análisis, con intervalos al 95 % y Wilcoxon pareado, está en `python/notebooks/thesis_ch5.ipynb` y la lectura en `docs/reproduccion-tesis-cap5.md`, ambos en `bayes-som-paper`.
- **Antes, con 3 repeticiones** (6-12-2026, rejilla rectangular), salió el diagnóstico que motivó el protocolo: la primera capa aísla el grupo raro y la segunda lo vuelve a mezclar. Ese diagnóstico se conocía al escribir las hipótesis y así consta en el protocolo.

### E2. Variantes de la segunda capa del SOM bayesiano (B18)

- **Pregunta:** ¿qué forma de combinar las capas conserva lo que aísla la primera?
- **Diseño:** en cada repetición, la primera capa (`TwoLayerBayesSOM`) se ajusta una vez y solo se reajusta la segunda con cada variante. También se ajusta el bayesiano de una capa, para comparar por pares.
- **Variantes:**

  | Nombre en el código | Qué cambia | Correspondencia en el protocolo |
  |---|---|---|
  | `base` | Mapa final de 10 × 10, mismo peso por estrato | V3a (con el mismo número de nodos por estrato coincide con V1) |
  | `v1_map15` | Mapa final de 15 × 15 | V2 |
  | `v2_uniform` | Cada prototipo pesa 1 | V1, la de la tesis |
  | `v2_rare` | Más peso a los nodos con pocos puntos | V3c |
  | `v3_low_noise` | Prior informativo de τ², centrado en 0,01 | V4 |
  | `v5_draws` | 10 muestras de la posterior por prototipo | V6a (añadida al protocolo) |
  | `v5_whiten` | Métrica de Mahalanobis de la dispersión dentro del nodo | V6b (añadida al protocolo) |
  | `v5_mean_sd` | Prototipo y desviación típica de sus puntos | V6c (añadida al protocolo) |
  | `v1_v5_whiten` | Mapa de 15 × 15 y Mahalanobis | V2 con V6b |

- **Etiqueta jerárquica (V5):** se mide en todas las variantes como `outlier_contamination_hierarchical`. En este diseño separa el grupo raro por construcción, porque no comparte estrato con su clon; es una cota de referencia, no una mejora.
- **Script y versión:** `two_layer_variants.py`, commit `dbb708c` (7-12-2026, 17:56).
- **Resultados:** `two_layer_variants.json` y `.csv` (200 filas: 20 repeticiones × 10 modelos), en `bayes-som-paper`.

### E3. Sensibilidad de la distancia de imagen a sus elecciones (B21)

- **Pregunta:** la del tribunal de la tesis (p. 104): cuánto depende el resultado de los niveles de intensidad, de α y de la forma de la distancia, y si la diferencia entre dos capas y una cambia de signo.
- **Rejilla:** 60 combinaciones aplicadas a los cuatro modelos de E1:
  - niveles: los de la tesis (1/0,75/0,5/0,25), sin fondo, estrechos y solo el ganador;
  - α: 0; 0,25; 0,5; 0,75 y 1;
  - forma: sin centrar, centrada y GD*.
- **Medidas:** suma de diferencias, stress con escala óptima y Spearman.
- **Script y versión:** `image_sensitivity.py`, commit `dbb708c`. El script sugiere 10 repeticiones, pero se ejecutó con 20.
- **Resultados:** `image_sensitivity.csv` (4.800 filas), en `bayes-som-paper`. La lectura está en `docs/notas-distancia-imagen.md` y `papers/correcciones-tribunal.md` (B22).

### E4. Sensibilidad al reparto en estratos e imagen bayesiana sin fondo

- **Pregunta:** ¿la mejora o el empeoramiento de las dos capas se debe a los estratos (conocimiento previo) o a la estructura de dos capas?
- **Repartos:**
  - `tesis`: la tabla 5.2;
  - `aleatorio`: estratos sin información;
  - `alineado`: estratos por zona, con el grupo raro junto a su clon;
  - `outlier_junto`: todo el grupo raro en el estrato 1;
  - `uno`: un solo estrato.
- **Modelos:** solo se reajustan los de dos capas, porque los de una no dependen de los estratos.
- **Medidas:** GD de la tesis sin centrar y GD*; GD* con la pertenencia sin fondo y tres costes (δ, Manhattan en el mapa y euclídeo en el mapa).
- **Script y versión:** `strata_sensitivity.py`, commit `f500b02` (7-12-2026, 18:27).
- **Resultados:** `strata_sensitivity.csv` (1.200 filas), en `bayes-som-paper` (commit `3d0fcc4`).
- **Relación con el protocolo:** cubre el diseño D3 con las semillas antiguas. D3 se repite en B19 con las nuevas.

### E5. Aislamiento del grupo raro según el reparto en estratos (SOM clásico)

- **Pregunta:** con los repartos de E4, ¿cambian el aislamiento, el prototipo más cercano y la contaminación del grupo raro? Si la mejora se mantiene con estratos aleatorios o con uno solo, se debe a las dos capas y no al conocimiento previo.
- **Modelos:** solo el SOM clásico, con una capa y con dos capas para cada reparto.
- **Script:** `isolation_strata.py`, commit `e2474b3` (docstring en `31336d4`).
- **Resultados:** `python/reports/isolation_strata.csv` en el PC (120 filas: 20 repeticiones × 6), generado a las 18:06. **No está en `bayes-som-paper`.**

### E6. Ruido en la dirección z − x y medidas de grafo

- **Pregunta:** el grupo raro solo se separa en la dirección z − x, donde la covarianza de los datos es singular. ¿Qué pasa si se añade ruido en esa dirección?
- **Configuraciones:** varianza del ruido 0; 0,002 y 0,008. Sin ruido se ejecutan los cinco repartos de E4; con ruido, solo `tesis`, `aleatorio` y `uno`.
- **Modelos:** los de E4, y además el bayesiano de dos capas con media blanqueada (V6b). Aquí el bayesiano de dos capas es `TwoLayerBayesSOM`; en E4 era el envoltorio `TwoLayer`, por eso los números de E4 y E6 no coinciden exactamente.
- **Medidas:** las de E4, más la distancia de grafo con Dijkstra y con el árbol de Kruskal y el grafo esperado centrado.
- **Repeticiones y semillas:** 20 repeticiones. Datos `1000 + r`, repartos `5000 + r` y ruido `7000 + r`, con r = 0…19.
- **Script y versión:** `strata_sensitivity.py`, commit `e2474b3`. El docstring cambia en `31336d4` con el mismo código.
- **Resultados:** `python/reports/strata_sensitivity_v2.csv` (5.960 filas) en `bayes-som-paper`, commit `aff79a8`. La lectura está en `docs/reproduccion-tesis-cap5.md` del mismo repositorio.
- **Relación con el protocolo:** cubre el diseño D7 y la variante V6b con las semillas antiguas; D7 se repite en B19 con las nuevas.

## Separación de las semillas

Las líneas E1 a E6 usan las semillas 1000 a 1019 para los datos y 5000 a 5019 para los
estratos. Para que los resultados confirmatorios no se ajusten, ni por casualidad, a las
mismas realizaciones, **B19 usa semillas nuevas**, fijadas en el protocolo: r = 1…n para los
datos, 3000 + r para los repartos aleatorios de estratos y 10000 a 10004 para el piloto.

## Qué falta para cerrar este registro

- E5: indicar dónde quedan sus resultados en `bayes-som-paper` (falta la ruta y el commit).
- E5: escribir su lectura en `bayes-som-paper/docs/`, como ya están las de E1 a E4 y E6.
