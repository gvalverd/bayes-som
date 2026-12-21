# Quick start

```python
import numpy as np
from bayessom import BayesSOM

# four groups in three dimensions
rng = np.random.default_rng(42)
centres = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4]])
x = np.vstack([rng.normal(c, 0.5, size=(150, 3)) for c in centres])

som = BayesSOM(rows=6, cols=6, random_state=0).fit(x)

som.weights_mean_.shape      # (36, 3): one prototype per node, original scale
som.predict(x[:5])           # most probable node of each point
som.predict_proba(x[:5])     # (5, 36): probability of belonging to each node
som.u_matrix()               # (6, 6): distances between neighbouring prototypes
```

`BayesSOM` follows the scikit-learn conventions: settings go to the constructor, `fit`
returns the model, and fitted attributes end with an underscore. Every public class and
function is documented: try `help(BayesSOM)` or `help(BayesSOM.fit)`.

The main settings are the size of the map (`rows`, `cols`), its `topology`
(`"rectangular"` or `"hexagonal"`), the length of the chain (`n_iter`, `burn_in`, `thin`)
and the hyperparameters (`priors=Priors(...)`). Variables are standardised by default and
results are returned on the original scale. `fit` also accepts `sample_weight`.

## Uncertainty and soft membership

Each node has a posterior distribution, not just a value. Nodes supported by few points
have wider posteriors, which tells you which segments to trust:

```python
som.weights_sd_              # (36, 3): posterior standard deviation of each prototype
proba = som.predict_proba(x) # rows sum to 1
ambiguous = proba.max(axis=1) < 0.5   # points between two regions of the map
```

The neighbourhood scale `ℓ` is sampled too. Its posterior says how far the influence of a
node reaches on the map, and its trace helps to check convergence:

```python
np.median(som.ell_posterior_)   # estimated neighbourhood scale, in node units
som.trace_ell_                  # value at every Gibbs iteration
```

Classical quality measures are available for comparison: `som.quantization_error(x)`,
`som.topographic_error(x)` and `som.topology_preservation()` (Spearman correlation between
distances on the map and between prototypes).

## Detecting profiles the map has not seen

The posterior predictive density `p(x | data)` is low for points unlike anything in the
training data. `unknown_profile` flags points below the 1 % quantile of the training
points (set with `unknown_quantile`):

```python
new = np.array([[10.0, 10.0, 10.0],    # far from every group
                [0.0, 0.0, 0.0]])      # centre of a known group
som.unknown_profile(new)   # array([ True, False])
som.log_predictive(new)    # the underlying log densities
```

A classical SOM would send the first point to its closest node without warning.

## Reusing the node correlation as a prior

`node_correlation()` returns the estimated correlation between nodes, `C(ℓ̂)`. Used as the
prior covariance of segment-level effects in a hierarchical model, it lets sparse
segments borrow strength from similar segments instead of from all of them equally:

```python
corr = som.node_correlation()   # (36, 36), symmetric positive definite
segment = som.predict(x)        # segment of each customer

# For example, in PyMC:  effect = pm.MvNormal("effect", mu=0, cov=sigma**2 * corr)
#                        y_hat = ... + effect[segment]
```
