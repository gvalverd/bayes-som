# Especificación: SOM bayesiano de una y dos capas

> Fuente: borrador *A bayesian model for one-layer and deep Self Organizing Maps*
> (Gabriel Valverde y José Mira, 2018-2019, repositorio privado `gvalverd/SOM`), y el
> SOM de dos capas por estratos de la tesis UCM (2023) y de *Applied Sciences* 11, 6241
> (2021). Este documento fija el modelo que implementan **las dos** versiones de la
> librería (Python y Scala/Spark). Si una cambia el modelo, cambia antes este documento.
> Estado: **aprobada**. Las decisiones D1 a D4 están resueltas (sección 7, 6 de diciembre de 2026).

## 1. Idea

Un SOM clásico tiene dos pasos: competición (cada punto va a su nodo ganador) y
cooperación (los vecinos del ganador en el mapa también se mueven hacia el punto). El
borrador traduce la cooperación a probabilidad: **los pesos de los nodos son un campo
gaussiano sobre el mapa, con correlación que decae con la distancia entre nodos**. Dos
nodos vecinos tienen pesos parecidos porque el prior los correla, no porque un algoritmo
los arrastre. La competición pasa a ser una **pertenencia probabilística** de cada punto
a los nodos.

Lo que da esto frente al SOM clásico:
- incertidumbre de los pesos y de la pertenencia de cada punto;
- un nodo con pocos datos toma información de sus vecinos (eso es lo que KKBox usa como
  prior de efectos por segmento);
- un punto nuevo tiene una densidad predictiva: si es baja, el mapa no conoce ese perfil;
- la escala de vecindad (el radio de Kohonen) se estima en vez de fijarse a mano.

## 2. Modelo de una capa

Datos: x_i ∈ R^p, i = 1..n, con pesos de muestra opcionales v_i > 0 (por defecto 1).
Mapa: K = R × C nodos con coordenadas r_k en una rejilla rectangular o hexagonal;
d_kl es la distancia euclídea entre r_k y r_l.

```
Correlación del mapa     C(ℓ)_kl = exp(-d_kl / ℓ)                (+ 1e-6 en la diagonal)
Escala de vecindad       ℓ ~ Uniforme discreta sobre L = {ℓ_1, ..., ℓ_M}
Pesos de los nodos       w_·j ~ N(m_j 1_K, s_j² C(ℓ))            j = 1..p, independientes
Proporciones             π ~ Dirichlet(a_0 1_K)
Pertenencia              z_i | π ~ Categórica(π)
Observación              x_ij | z_i = k ~ N(w_kj, τ_j²)          independientes en j
Hiperpriors              τ_j² ~ InvGamma(a_τ, b_τ),  s_j² ~ InvGamma(a_s, b_s),  m_j ~ N(0, 10²)
```

Con los datos estandarizados, los valores por defecto son a_0 = 1, a_τ = b_τ = 1,
a_s = 2, b_s = 1 y L = 12 valores log-espaciados entre 0,5 y max(R, C).

## 3. Inferencia: Gibbs con estadísticos suficientes

Cada iteración:

1. **Pertenencia.** P(z_i = k) ∝ π_k ∏_j N(x_ij; w_kj, τ_j²). Se guardan estas
   probabilidades (pertenencia blanda) y se muestrea z_i.
2. **Estadísticos suficientes** por nodo, ponderados por v_i:
   n_k = Σ v_i [z_i = k], S_kj = Σ v_i x_ij [z_i = k], Q_j = Σ v_i (x_ij − w_{z_i j})².
3. **Proporciones.** π ~ Dirichlet(a_0 + n).
4. **Pesos** (conjugado), para cada j:
   Λ = C(ℓ)⁻¹ / s_j² + diag(n) / τ_j²;  μ* = Λ⁻¹ (C(ℓ)⁻¹ m_j 1 / s_j² + S_·j / τ_j²);
   w_·j ~ N(μ*, Λ⁻¹).
5. **Ruido.** τ_j² ~ InvGamma(a_τ + N/2, b_τ + Q_j / 2), con N = Σ v_i.
6. **Escala del campo.** s_j² ~ InvGamma(a_s + K/2, b_s + (w_·j − m_j)ᵀ C⁻¹ (w_·j − m_j) / 2).
7. **Media.** m_j conjugado normal.
8. **Vecindad.** ℓ ~ P(ℓ_m) ∝ ∏_j N(w_·j; m_j 1, s_j² C(ℓ_m)) sobre la rejilla L
   (Gibbs "griddy": las M matrices y sus factorizaciones se calculan una vez).

Los pasos 1 y 2 son los únicos que recorren los datos: en Spark son un `map` por
partición y un `reduce` de (n, S, Q), y los pasos 3 a 8 corren en el driver con matrices
K × K (K ≈ 100-400). Es el mismo patrón map/reduce del SOM de dos capas de la tesis.

**Inicialización.** Plano de las dos primeras componentes principales (como el SOM
clásico), que fija la orientación del mapa. **Simetrías.** El prior solo es invariante
a las simetrías de la rejilla (giros y reflexiones): las muestras se alinean con la
inicialización antes de promediar.

**Calentamiento con vecindad grande (opcional).** Durante las primeras iteraciones ℓ se
fija en su valor máximo, que ordena el mapa como la fase gruesa de Kohonen; después se
libera.

## 4. Salidas

- Media y desviación a posteriori de los pesos de cada nodo; U-matriz.
- Pertenencia blanda de cada punto (media a posteriori de P(z_i = k)).
- Distribución a posteriori de ℓ y matriz C(ℓ̂), que otros modelos usan como prior de
  vecindad (en KKBox, el efecto del descuento por celda).
- Error de cuantización, error topográfico y conservación de la topología (Spearman
  entre distancias en el mapa y entre prototipos). El error topográfico de Kohonen sale
  más alto que en un SOM clásico, porque el modelo permite que dos nodos no contiguos
  representen el mismo grupo; por eso el criterio de calidad es la conservación de la
  topología.
- Desde la versión 0.2, las medidas de conservación del espacio métrico de la tesis
  (sección 5.3): distancia de imagen (Utsugi, 1997) y distancia de grafo, con las
  ambigüedades del texto resueltas y documentadas en `python/src/bayessom/quality.py`.
- Densidad predictiva log p(x_nuevo | datos) y su cuantil respecto a los de
  entrenamiento: por debajo del umbral, el perfil se marca como poco conocido.

## 5. Dos capas por estratos

Con estratos h = 1..H (dados por el usuario):
1. Un mapa de una capa por estrato.
2. Un segundo mapa sobre la unión de los prototipos a posteriori de la primera capa, con
   peso de muestra v = (Σ_h K_h / H) / K_h para cada prototipo del estrato h: todos los
   estratos entran en el segundo mapa con el mismo peso total, y la suma de pesos es el
   número de prototipos (no el de datos, para no fingir más evidencia de la que hay).
3. Cada punto se proyecta componiendo pertenencias: P(nodo2 = k | x) = Σ_l P(nodo1 = l | x) P(nodo2 = k | prototipo l).

## 6. Diferencias con el borrador, y por qué

| Borrador | Aquí | Motivo |
|---|---|---|
| Verosimilitud secuencial: x(n) condicionada a x(n−1), emulando la actualización en línea | Observaciones intercambiables dado el nodo, y la vecindad en el prior de los pesos | La versión secuencial depende del orden de la muestra y tiene I·J·I·J términos por observación; la vecindad sigue estando, en el prior | 
| Correlación ρ = α / distancia en el texto y exp(−α·d) en el código | exp(−d / ℓ), con ℓ = 1/α | Es la del código, es definida positiva y tiene la interpretación de radio |
| Pertenencia proporcional a la distancia al nodo | Proporcional a la verosimilitud (inversa de la distancia) | En el borrador está invertido; el texto dice "inversamente proporcional" |
| Priors uniformes impropios | Conjugados débiles y propios | Gibbs exacto y posterior propia |
| α decreciente "con las iteraciones" | ℓ con posterior propia y calentamiento opcional | Se estima en vez de programarse |

El código R del borrador no se ejecuta (la función de verosimilitud no tiene cuerpo, la
distancia del mapa usa el índice de la muestra y faltan variables). No se porta: se
implementa esta especificación.

## 7. Decisiones (resueltas el 6 de diciembre de 2026)

- **D1.** Se adopta la formulación intercambiable (sección 6, primera fila). La
  secuencial del borrador puede añadirse más adelante como variante experimental.
- **D2.** Autores: Gabriel Antonio Valverde Castilla y José Manuel Mira McWilliams. Licencia dual:
  MIT o GPL-3.0 o posterior, a elección de quien lo use (`LICENSE`).
- **D3.** Nombres: `bayes-som` en PyPI, `io.github.gvalverd:bayes-som-spark_2.13` en
  Maven Central y, para el paquete de R, `bayesSOM` en CRAN.
- **D4.** La librería se publica antes que los artículos, para reservar los nombres, y
  sirve como material reproducible de todos ellos.
