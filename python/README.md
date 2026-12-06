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
