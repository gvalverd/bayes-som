"""bayes-som: Bayesian one- and two-layer self-organizing maps.

A self-organizing map (SOM) places high-dimensional data on a two-dimensional grid of
nodes so that nearby nodes represent similar data. ``bayes-som`` turns the classical
algorithm into a probabilistic model, fitted by Gibbs sampling:

- the node weights are a Gaussian random field on the grid, whose correlation decays with
  the distance between nodes, so the SOM's "cooperation" step becomes a prior;
- every point belongs to every node with a posterior probability (soft membership);
- the neighbourhood scale is estimated, not fixed by a schedule;
- a posterior predictive density flags profiles the map has not seen.

Main entry points
-----------------
BayesSOM
    One-layer Bayesian SOM.
TwoLayerBayesSOM
    One map per stratum and a second map on their prototypes, so that small strata are not
    absorbed by large neighbours.
Priors
    Hyperparameters of the model.
quality
    Measures of how well a fitted map (Bayesian or classical) preserves the metric
    structure of the data.
datasets
    A synthetic subscription panel with planted effects, and a reader for your own copy
    of the KKBox churn data.

The model is specified in ``spec/MODELO.md`` of the repository; the Scala/Spark version
implements the same specification.

Examples
--------
>>> import numpy as np
>>> from bayessom import BayesSOM
>>> rng = np.random.default_rng(0)
>>> x = np.vstack([rng.normal(c, 0.3, size=(50, 2)) for c in (-2, 2)])
>>> som = BayesSOM(rows=4, cols=4, n_iter=60, burn_in=30, warmup_fixed_ell=10).fit(x)
>>> som.predict_proba(x).shape
(100, 16)
"""

from . import datasets, quality
from .model import BayesSOM, Priors
from .two_layer import TwoLayerBayesSOM

__all__ = ["BayesSOM", "Priors", "TwoLayerBayesSOM", "datasets", "quality"]
__version__ = "0.2.0"
