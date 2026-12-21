# bayes-som

**Bayesian self-organizing maps in Python and Apache Spark: soft membership, estimated
neighbourhood, uncertainty per node and detection of profiles the map has not seen.**

[![CI](https://github.com/gvalverd/bayes-som/actions/workflows/ci.yml/badge.svg)](https://github.com/gvalverd/bayes-som/actions/workflows/ci.yml)
[![License: MIT or GPL-3.0+](https://img.shields.io/badge/license-MIT%20%7C%20GPL--3.0--or--later-blue.svg)](https://github.com/gvalverd/bayes-som/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Documentation](https://img.shields.io/badge/docs-gvalverd.github.io%2Fbayes--som-informational.svg)](https://gvalverd.github.io/bayes-som/)

[Documentation](https://gvalverd.github.io/bayes-som/) ·
[Model specification](https://github.com/gvalverd/bayes-som/blob/main/spec/MODELO.md) ·
[Changelog](https://github.com/gvalverd/bayes-som/blob/main/CHANGELOG.md) ·
[Contributing](https://github.com/gvalverd/bayes-som/blob/main/CONTRIBUTING.md) ·
[Versión en español](https://github.com/gvalverd/bayes-som/blob/main/README.es.md)

A self-organizing map (SOM) places high-dimensional data on a two-dimensional grid of
nodes so that nearby nodes represent similar data. It is a common way to segment
customers, patients or industrial states and to show the result as a map.

`bayes-som` replaces the two heuristic steps of Kohonen's algorithm, competition and
cooperation, with a probabilistic model fitted by Gibbs sampling. The node weights are a
Gaussian random field on the grid, so neighbouring nodes have similar weights because the
prior correlates them, not because a learning-rate schedule says so. From that model you
get what the classical SOM does not give:

| | Classical SOM | `bayes-som` |
|---|---|---|
| Node weights | point estimate | posterior mean **and standard deviation** |
| Assignment of a point | one winning node | **probability of belonging to every node** |
| Neighbourhood radius | fixed by a schedule | **estimated from the data** (posterior of `ℓ`) |
| New, unseen profiles | always mapped to some node | **flagged** by the posterior predictive density |
| Relation between segments | implicit in the picture | **node correlation matrix** reusable as a prior |
| Small but relevant groups | absorbed by large neighbours | **protected** by the two-layer map by strata |
| Data that do not fit in memory | — | **same sampler on Apache Spark** (Scala) |

It also implements the image and graph distances of Valverde (2023) to measure how well a
map preserves the metric structure of the data, for Bayesian and classical maps alike.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Uncertainty and soft membership](#uncertainty-and-soft-membership)
- [Detecting profiles the map has not seen](#detecting-profiles-the-map-has-not-seen)
- [Reusing the node correlation as a prior](#reusing-the-node-correlation-as-a-prior)
- [Two-layer maps for rare strata](#two-layer-maps-for-rare-strata)
- [Measuring how well a map preserves distances](#measuring-how-well-a-map-preserves-distances)
- [Large data: Scala and Apache Spark](#large-data-scala-and-apache-spark)
- [How it works](#how-it-works)
- [API overview](#api-overview)
- [Example data and tutorial](#example-data-and-tutorial)
- [Getting help](#getting-help)
- [Citing](#citing)
- [Contributing, licence and authors](#contributing-licence-and-authors)

## Installation

`bayes-som` needs Python 3.10 or later, NumPy and SciPy. Until the first release on PyPI,
install it from GitHub:

```bash
pip install "git+https://github.com/gvalverd/bayes-som.git#subdirectory=python"
```

Once on PyPI it will be `pip install bayes-som`. For development (tests, linting and the
benchmarks against MiniSom):

```bash
git clone https://github.com/gvalverd/bayes-som.git
cd bayes-som
pip install -e "python[dev,benchmarks]"
pytest python/tests
```

The Scala/Spark version needs JDK 17 and sbt; see
[Large data](#large-data-scala-and-apache-spark).

## Quick start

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

## Two-layer maps for rare strata

When the data come in strata of very different size (regions, product lines, types of
customer), a single map gives most nodes to the large strata, and a small but relevant
group can end up sharing nodes with a large neighbour. `TwoLayerBayesSOM` fits one map per
stratum and then a final map on the prototypes of all strata, with each stratum carrying
the same total weight [(Valverde et al., 2021)](https://doi.org/10.3390/app11146241):

```python
from bayessom import TwoLayerBayesSOM

big = rng.normal(0, 1, size=(2000, 3))
small = rng.normal([2.5, 0, 0], 0.2, size=(40, 3))   # 2 % of the data, next to `big`
x2 = np.vstack([big, small])
strata = np.r_[np.zeros(2000, int), np.ones(40, int)]

two = TwoLayerBayesSOM(first={"rows": 4, "cols": 4},
                       second={"rows": 8, "cols": 8}).fit(x2, strata)

two.predict(x2, strata)                      # node of the final map
two.predict_proba(x2, strata)                # (2040, 64) soft membership
two.predict_hierarchical(x2[-3:], strata[-3:])
# rec.array([(1, 3, 19), ...], dtype=[('stratum', ...), ('node1', ...), ('node2', ...)])
```

The second layer has options for harder cases: a larger final map, other weightings
(`weighting="uniform"` or `"rare"`), a low-noise prior (`second_noise=0.01`), and
prototypes passed as distributions (`representation="draws"`, `"whiten"` or
`"mean_sd"`). `refit_second(...)` tries them without refitting the first layer.

## Measuring how well a map preserves distances

A good map keeps far points far and close points close. `bayessom.quality` compares the
Euclidean distances between points with distances "through the map":

```python
from bayessom import quality

report = quality.thesis_report(som, x, sample=200)   # image and graph distances
report["graph"]["spearman"]       # 1 = the order of distances is fully preserved
report["graph"]["stress_scaled"]  # Kruskal's stress-1, lower is better

report = quality.bayesian_report(som, x, sample=200) # measures with membership images
```

The functions take plain arrays (node weights, node coordinates, winning nodes or
memberships), so they work with maps from other libraries. With
[MiniSom](https://github.com/JustGlowing/minisom), for example:

```python
from minisom import MiniSom
from bayessom.grid import coordinates

mini = MiniSom(6, 6, 3, sigma=1.5, learning_rate=0.5, random_seed=0)
mini.train_batch(x, 2000)
weights = mini.get_weights().reshape(36, -1)          # node k = row * 6 + col
winners = np.array([i * 6 + j for i, j in (mini.winner(v) for v in x[:200])])

d_map = quality.graph_distance(weights, coordinates(6, 6), winners)
quality.conservation(x[:200], d_map)   # MetricConservation(sum_abs_diff=..., spearman=...)
```

The module documentation (`help(quality)`) lists each measure, its reference and the
choices made where the original definitions were ambiguous.

## Large data: Scala and Apache Spark

The Scala version implements the same specification on Apache Spark. Each Gibbs iteration
reads the data once, as a `mapPartitions` followed by a `treeReduce`; everything else runs
on the driver with K x K matrices.

```scala
import io.github.gvalverd.bayessom._

val model = new BayesSOM(rows = 10, cols = 10).fit(df, "features")
model.transform(df, "features")   // adds the columns `node` and `unknownProfile`

new TwoLayerBayesSOM(new BayesSOM(4, 4), new BayesSOM(8, 8))
  .fit(df, "features", "stratum")
```

Build and test with JDK 17 and sbt: `cd scala && sbt test`. The test suite checks that,
on the same data, the Scala results stay within fixed tolerances of the Python reference.
The Maven Central release (`io.github.gvalverd:bayes-som-spark_2.13`) is pending.

## How it works

For `n` points in `p` dimensions and a map of `K` nodes:

```text
w_·j  ~ N(m_j 1, s_j² C(ℓ))       weights of variable j over the nodes: a Gaussian field
C(ℓ)_kl = exp(−d_kl / ℓ)          correlation decays with the distance d_kl on the map
π     ~ Dirichlet(a0)             proportion of points in each node
z_i   ~ Categorical(π)            node of point i
x_ij | z_i = k ~ N(w_kj, τ_j²)    observation
τ_j², s_j² ~ inverse gamma,  m_j ~ normal,  ℓ ~ uniform on a grid
```

All full conditionals are conjugate. The sampler splits into one step that reads the data
(memberships and sufficient statistics, in chunks) and steps that only involve K x K
matrices, which is what makes the Spark version straightforward. The map is initialised
on the plane of the first two principal components, which fixes its orientation, and `ℓ`
is held at its largest value for the first iterations so that the map unfolds first.

The full specification, including every difference from the authors' original draft and
its reason, is in [`spec/MODELO.md`](https://github.com/gvalverd/bayes-som/blob/main/spec/MODELO.md)
(in Spanish).

## API overview

| Object | Purpose |
|---|---|
| `BayesSOM` | One-layer Bayesian SOM: `fit`, `predict`, `predict_proba`, `log_predictive`, `unknown_profile`, `node_correlation`, `u_matrix`, quality measures |
| `TwoLayerBayesSOM` | One map per stratum and a final map: `fit`, `predict`, `predict_proba`, `predict_hierarchical`, `refit_second` |
| `Priors` | Hyperparameters of the model |
| `bayessom.quality` | Image, graph, Wasserstein and IMED distances; `conservation`, `thesis_report`, `bayesian_report` |
| `bayessom.grid` | Node coordinates, distances and correlation of the weight field |
| `bayessom.stats` | Memberships and sufficient statistics (the data step of the sampler) |
| `bayessom.datasets` | Synthetic subscription panel with planted effects; reader for your own KKBox files |

The [API reference](https://gvalverd.github.io/bayes-som/api/) is generated from the
docstrings.

## Example data and tutorial

`bayessom.datasets.make_subscription_panel()` generates customers of a music-streaming
subscription with the structure of the KKBox churn data: plans in strata of very different
size, a small group of paying inactives, and planted effects whose true values come with
the data. The [tutorial](https://gvalverd.github.io/bayes-som/guide/tutorial/) uses it for
a full analysis: segments, the group at risk, unseen profiles and churn per segment
borrowing from similar segments. `load_kkbox(folder)` builds the same panel from your own
copy of the KKBox files; the package never includes or downloads them.

## Getting help

- Questions on use and bug reports: [open an issue](https://github.com/gvalverd/bayes-som/issues/new/choose).
- Inside Python: `help(bayessom)`, `help(BayesSOM)`, `help(quality)`.

## Citing

If you use `bayes-som` in your work, please cite the software (see
[`CITATION.cff`](https://github.com/gvalverd/bayes-som/blob/main/CITATION.cff); GitHub
shows a "Cite this repository" button) and, for the two-layer map:

> G. A. Valverde Castilla, J. M. Mira McWilliams and B. González-Pérez. One-Layer vs.
> Two-Layer SOM in the Context of Outlier Identification: A Simulation Study. *Applied
> Sciences* 11(14), 6241 (2021). https://doi.org/10.3390/app11146241

A software paper for the Journal of Open Source Software is in preparation.

## Contributing, licence and authors

Contributions are welcome in English or Spanish; see
[`CONTRIBUTING.md`](https://github.com/gvalverd/bayes-som/blob/main/CONTRIBUTING.md).

Licensed under either of the MIT licence or the GNU General Public License v3.0 or later,
at your option.

Authors: Gabriel Antonio Valverde Castilla (Universidad Villanueva) and José Manuel Mira
McWilliams (Universidad Politécnica de Madrid). Parts of the code and documentation were
written with generative AI and reviewed by the authors; see the AI usage disclosure in
[`paper/paper.md`](https://github.com/gvalverd/bayes-som/blob/main/paper/paper.md).
