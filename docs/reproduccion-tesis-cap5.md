# Reproducción del capítulo 5 de la tesis (tabla 5.3)

> Primera ejecución, 6 de diciembre de 2026: **3 repeticiones**. La tarea B06 la repite con
> 20, rejilla hexagonal y el número de iteraciones de la tesis. Los números de abajo son
> orientativos, no un resultado para publicar.

## Aviso sobre la tabla 5.3

Según Gabriel (6 de diciembre de 2026), la tabla 5.3 de la tesis es un borrador de
maqueta que no se sustituyó por los valores reales; los correctos se presentaron en la
diapositiva de la defensa. La misma tabla, con los mismos valores terminados en 456, está
también como tabla 3 del artículo publicado en *Applied Sciences* 11(14), 6241 (2021).
**No se compara nada con esos números.** El diseño que se reproduce aquí (outlier en
(0,49, 0,81, 0,39) con 90 puntos y reparto 0/45/0/45 por estratos) coincide con el de la
tesis y el del artículo publicado; un borrador de 2020-2021 usaba otro (outlier con z = 0,78
y 600 + 600 puntos en los estratos 3 y 4, y en el texto un clon de la componente 3).

## Qué se ha reproducido

- **Datos:** tablas 5.1 y 5.2 de la tesis. Son seis componentes gaussianas en el plano
  z = x, con 3.000 puntos cada una, y un outlier de 90 puntos, clon de la componente 6
  desplazado a z = x − 0,1. La covarianza en (x, y) es la de la ecuación (8). Hay cuatro
  estratos.
- **Modelos:** SOM clásico (MiniSom, σ = 0,5, tasa 0,05, inicialización por componentes
  principales) y SOM bayesiano. Cada uno con una capa de 10 × 10 y con dos capas: cuatro
  mapas de 10 × 10 por estrato y uno final de 10 × 10 sobre sus 400 prototipos.
- **Medidas:** distancia de imagen y de grafo de la sección 5.3 (`bayessom.quality`),
  calculadas sobre 600 puntos más 60 del outlier. Se dan en la forma de la tesis (suma de
  diferencias absolutas entre matrices de distancias) y en formas comparables (Spearman).
  También se mide si el outlier queda representado: distancia de su media al prototipo más
  cercano, y proporción de puntos de otras componentes en sus nodos.

## Resultados (media ± desviación típica, 3 repeticiones)

| Medida | Clásico 1 capa | Clásico 2 capas | Bayesiano 1 capa | Bayesiano 2 capas |
|---|---|---|---|---|
| Imagen, suma de diferencias (como la tesis; menor es mejor) | 248.799 ± 2.599 | 252.063 ± 3.123 | 247.793 ± 1.992 | 250.452 ± 2.654 |
| Imagen, Spearman (mayor es mejor) | 0,590 ± 0,018 | 0,588 ± 0,029 | 0,264 ± 0,028 | 0,322 ± 0,043 |
| Imagen centrada, Spearman | 0,941 ± 0,001 | 0,945 ± 0,004 | 0,821 ± 0,012 | 0,815 ± 0,013 |
| Grafo, suma de diferencias (como la tesis; menor es mejor) | 58.304 ± 1.114 | 67.503 ± 678 | 142.931 ± 18.981 | 113.696 ± 10.759 |
| Grafo, Spearman | 0,960 ± 0,001 | 0,945 ± 0,007 | 0,906 ± 0,010 | 0,876 ± 0,023 |
| Outlier: prototipo más cercano a su media | 0,088 ± 0,006 | 0,082 ± 0,010 | 0,048 ± 0,008 | 0,066 ± 0,010 |
| Outlier: contaminación de sus nodos | 0,978 ± 0,002 | 0,981 ± 0,001 | 0,940 ± 0,007 | 0,965 ± 0,006 |

## Lectura

1. **La ventaja de las dos capas en las distancias globales no aparece en esta configuración.** Con el SOM
   clásico, las dos capas no mejoran ninguna de las dos distancias; empeoran ligeramente.
   La diferencia de imagen está dentro del ruido; la de grafo, no. Con tres repeticiones
   no se puede cerrar, y la configuración no es idéntica: rejilla rectangular y menos
   iteraciones.
2. **El outlier no queda aislado en ningún caso.** Más del 94 % de los puntos de sus nodos
   son de otras componentes. Las dos capas no lo protegen aquí, y el motivo es concreto:
   en los estratos 2 y 4 el outlier está lejos de las demás componentes y tiene sus propios
   prototipos, pero en la segunda capa esos prototipos se mezclan con los de la componente
   6, que llegan en gran número desde el estrato 1. El ejemplo sintético de las pruebas
   (un estrato pequeño junto a uno grande) sí sale protegido, así que la protección
   depende de cómo se repartan los estratos.
3. **La distancia de imagen tal como está definida conserva mal el orden** (Spearman de
   0,26 a 0,59), porque suma todos los pares de nodos y d(x, x) no es cero. Centrada,
   restando los términos propios, pasa a 0,82-0,95. Para un paper conviene usar la versión
   centrada y explicarlo.
4. **Las sumas de diferencias dependen de la escala y del tamaño de la muestra.** No sirven
   para comparar entre ejemplos ni con los valores absolutos de la tesis, que además
   terminan todos en 456. Spearman o Frobenius reescalado sí son comparables.
5. **El SOM bayesiano coloca un prototipo más cerca del outlier** (0,048 frente a 0,088),
   pero conserva peor las distancias globales con las iteraciones usadas aquí. Hay que
   repetirlo con más iteraciones antes de sacar conclusiones.

## Dónde se pierde el outlier (diagnóstico, 2 repeticiones)

| | Contaminación de los nodos del outlier |
|---|---|
| 1.ª capa, estratos 2 y 4 | 0 %, con 5 a 8 nodos propios (clásico y bayesiano) |
| 2.ª capa (mapa final) | 97-98 % |
| Una sola capa | 93-98 % |

La primera capa aísla el outlier; la segunda lo vuelve a mezclar con los prototipos de la
componente 6, que llegan en gran número desde el estrato 1. La mejora tiene que venir de cómo
se combinan las capas.

## Qué falta (tarea B06)

- 20 repeticiones, rejilla hexagonal y las iteraciones de la tesis (2.000 épocas).
- Análisis de sensibilidad a σ, a la tasa de aprendizaje, al tamaño del mapa y al reparto
  de estratos, que es lo que pidió el revisor en la página 126.
- Las dos inicializaciones de la sección 5.2.4.
- Un reparto de estratos en el que el outlier no comparta segunda capa con su clon, para
  ver si es eso lo que decide el resultado.
- Variantes de la segunda capa: mapa final más grande, más peso a los prototipos de los
  estratos pequeños, menos ruido en la segunda capa bayesiana y etiqueta jerárquica
  (estrato, nodo de la primera capa).
- La medida de aislamiento del artículo: distancia media de los representantes de los
  puntos del outlier (pesos de su nodo ganador) al centro de su componente.
- Los valores reales de la diapositiva de la defensa, cuando aparezca, y el diseño con
  que se obtuvieron.

Reproducir: `python python/benchmarks/thesis_ch5.py --repetitions 20`.
