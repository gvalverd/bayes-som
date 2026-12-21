# bayes-som

> [English README](README.md) · [Documentación (en inglés)](https://gvalverd.github.io/bayes-som/)

**SOM bayesiano de una y dos capas, en Python y en Scala/Spark.**

Los pesos de los nodos son un campo gaussiano sobre el mapa, con correlación que decae
con la distancia entre nodos: la cooperación del SOM de Kohonen pasa a ser un prior. De
ahí salen la pertenencia blanda de cada punto, la escala de vecindad estimada, una
densidad predictiva para detectar perfiles que el mapa no conoce y una matriz de
correlación entre nodos que otros modelos pueden usar como prior de vecindad. La versión
de dos capas por estratos evita que los grupos pequeños se diluyan en sus vecinos.

Modelo: Gabriel Valverde y José Mira (borrador 2018-2019), con el SOM de dos capas de la
tesis de Gabriel (UCM, 2023). La especificación que siguen las dos implementaciones está
en [`spec/MODELO.md`](spec/MODELO.md).

> **Estado:** versión 0.2, todavía sin subir a PyPI ni a Maven Central. Autores: Gabriel Antonio Valverde Castilla
> y José Manuel Mira McWilliams. Licencia dual: MIT o GPL-3.0 o posterior
> ([`LICENSE`](LICENSE)). Las dos versiones compilan y pasan sus pruebas (Python con
> `pytest`; Scala/Spark con JDK 17 y sbt, incluida la paridad con Python).

| | Python (`python/`) | Scala/Spark (`scala/`) |
|---|---|---|
| Paquete | `bayes-som` (PyPI, pendiente) | `io.github.gvalverd:bayes-som-spark_2.13` (pendiente) |
| Datos | NumPy en memoria, por bloques | DataFrame o RDD, map/reduce por partición |
| Una capa | `BayesSOM` | `BayesSOM`, `BayesSOMModel` |
| Dos capas | `TwoLayerBayesSOM` | `TwoLayerBayesSOM` |
| Pruebas | `pytest` (8 pruebas) | ScalaTest con Spark local, más paridad con Python |

## Uso

```python
from bayessom import BayesSOM, TwoLayerBayesSOM
som = BayesSOM(rows=10, cols=10).fit(X)
som.predict_proba(X); som.unknown_profile(X_new); som.node_correlation()
TwoLayerBayesSOM().fit(X, strata)
```

```scala
import io.github.gvalverd.bayessom._
val model = new BayesSOM(rows = 10, cols = 10).fit(df, "features")
model.transform(df, "features")   // columnas node y unknownProfile
new TwoLayerBayesSOM(new BayesSOM(4, 4), new BayesSOM(8, 8)).fit(df, "features", "stratum")
```

## Cómo se trabaja

Con el equipo de [agentic-dev-team](https://github.com/gvalverd/agentic-dev-team), como
`kkbox-churn-agents`: `backlog.yaml`, `approvals.yaml`, `assets.yaml` y
`bash scripts/setup_wsl.sh` para preparar WSL (Python, JDK y sbt).
