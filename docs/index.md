# bayes-som

**Bayesian self-organizing maps in Python and Apache Spark: soft membership, estimated
neighbourhood, uncertainty per node and detection of profiles the map has not seen.**

A self-organizing map (SOM) places high-dimensional data on a two-dimensional grid of
nodes so that nearby nodes represent similar data. `bayes-som` replaces the two heuristic
steps of Kohonen's algorithm, competition and cooperation, with a probabilistic model
fitted by Gibbs sampling. The node weights are a Gaussian random field on the grid, so
neighbouring nodes have similar weights because the prior correlates them.

| | Classical SOM | `bayes-som` |
|---|---|---|
| Node weights | point estimate | posterior mean **and standard deviation** |
| Assignment of a point | one winning node | **probability of belonging to every node** |
| Neighbourhood radius | fixed by a schedule | **estimated from the data** |
| New, unseen profiles | always mapped to some node | **flagged** by the predictive density |
| Relation between segments | implicit in the picture | **node correlation matrix** reusable as a prior |
| Small but relevant groups | absorbed by large neighbours | **protected** by the two-layer map |
| Data that do not fit in memory | — | **same sampler on Apache Spark** |

```python
import numpy as np
from bayessom import BayesSOM

x = np.random.default_rng(0).normal(size=(500, 4))
som = BayesSOM(rows=6, cols=6).fit(x)
som.predict_proba(x)        # soft membership, (500, 36)
som.unknown_profile(x + 8)  # True for profiles the map has not seen
som.node_correlation()      # prior for segment-level models
```

**Where to go next**

- [Installation](installation.md)
- [Quick start](guide/quickstart.md): fitting, uncertainty, unseen profiles, node correlation
- [Tutorial](guide/tutorial.md): a full analysis of a synthetic subscription panel
- [Two-layer maps](guide/two-layer.md) for data in strata of very different size
- [Map quality](guide/quality.md): how well a map preserves distances, for any SOM
- [Scala and Spark](guide/spark.md) for large data
- [How it works](model.md) and the [API reference](api/index.md)
