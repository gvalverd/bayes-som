# bayes-som (Python)

SOM bayesiano de una y dos capas: pesos de los nodos como campo gaussiano sobre el mapa,
pertenencia blanda, escala de vecindad estimada y densidad predictiva para detectar
perfiles que el mapa no conoce. Especificación: `../spec/MODELO.md`.

```python
from bayessom import BayesSOM, TwoLayerBayesSOM

som = BayesSOM(rows=10, cols=10).fit(X)
som.predict_proba(X)        # pertenencia blanda a posteriori
som.unknown_profile(X_new)  # True si el perfil queda fuera de lo que el mapa conoce
som.node_correlation()      # C(ℓ̂): prior de vecindad para otros modelos

two = TwoLayerBayesSOM().fit(X, strata)   # estratos pequeños protegidos
```

## Conservación del espacio métrico (desde 0.2)

Las distancias de imagen y de grafo de la tesis (sección 5.3), para cualquier SOM:

```python
from bayessom.quality import thesis_report
thesis_report(som, X, sample=500)                 # imagen y grafo: suma |dif.|, Frobenius, Spearman
thesis_report(som, X, centred=True, path="mst")   # variantes documentadas en quality.py
```

Reproducción del capítulo 5 de la tesis: `python benchmarks/thesis_ch5.py --repetitions 20`
(necesita `pip install "bayes-som[benchmarks]"`).

## Instalación

```bash
pip install -e .            # desde este directorio, mientras no esté en PyPI
```
