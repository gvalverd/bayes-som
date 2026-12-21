---
title: 'bayes-som: Bayesian self-organizing maps in Python and Apache Spark'
tags:
  - Python
  - Scala
  - Apache Spark
  - self-organizing maps
  - Bayesian inference
  - Gibbs sampling
  - topology preservation
authors:
  - name: Gabriel Antonio Valverde Castilla
    orcid: 0000-0002-2521-4852
    affiliation: 1
  - name: José Manuel Mira McWilliams
    orcid: 0000-0001-6105-8714
    affiliation: 2
affiliations:
  - name: Universidad Villanueva, Madrid, Spain
    index: 1
  - name: Universidad Politécnica de Madrid, Spain
    index: 2
date: 9 December 2026
bibliography: paper.bib
---

# Summary

A self-organizing map (SOM) places high-dimensional data on a two-dimensional grid of
nodes so that nearby nodes represent similar data [@kohonen1982]. It is widely used to
segment customers, patients or industrial states and to show the result as a map.
`bayes-som` replaces the two heuristic steps of the classical algorithm, competition and
cooperation, with a probabilistic model. The weights of the nodes are a Gaussian random
field on the grid, with a correlation that decays with the distance between nodes, and
every data point belongs to every node with a posterior probability. The package fits this
model by Gibbs sampling and returns, besides the map, four things that the classical SOM
does not give: the uncertainty of each node, a soft membership for each point, an estimated
neighbourhood scale, and a predictive density that flags profiles the map has not seen.
It also implements a two-layer variant that fits one map per stratum and a second map on
their prototypes, so that small strata are not absorbed by large neighbours
[@valverde2021twolayer], and the image-based and graph-based distances of
@valverde2023thesis to measure how well a map preserves the metric structure of the data.
The same specification is implemented in Python, for data that fit in memory, and in Scala
on Apache Spark, where each Gibbs iteration is one pass of map and reduce over the data.

# Statement of need

Practitioners who use SOMs to make decisions need more than a picture. They need to know
which segments are well supported by data, whether a new individual resembles anything the
map has learned, and how much information a sparsely populated segment can borrow from
similar ones. Classical implementations give point estimates of the node weights and a
hard assignment, with the neighbourhood radius fixed by a schedule. `bayes-som` targets
researchers and data scientists who need those quantities with explicit uncertainty, for
three uses in particular:

- segment-level models with partial pooling: `node_correlation()` returns the estimated
  correlation between nodes, which can be used directly as the prior covariance of
  segment effects in a hierarchical model;
- out-of-distribution detection: the posterior predictive density of a new point is
  compared with that of the training data;
- protection of rare but relevant strata through the two-layer map.

The package was written for a churn and retention study on subscription data, where
customer segments feed a Bayesian model of the effect of discounts, and for the
reproducible re-analysis of the experiments in @valverde2021twolayer.

# State of the field

General-purpose SOM libraries such as MiniSom [@vettigli2018minisom] and
Somoclu [@wittek2017somoclu] in Python, and `kohonen` [@wehrens2018kohonen] in R, implement
the classical online or batch algorithms efficiently, including GPU and cluster versions in
Somoclu and multi-layer "super-organizing" maps in `kohonen`, but they return point
estimates. Probabilistic alternatives exist. @utsugi1997 placed a Gaussian smoothness prior
on the reference vectors and selected hyperparameters by evidence maximisation, and the
generative topographic mapping [@bishop1998gtm], available in Python through `ugtm`
[@gaspar2018ugtm],
defines a constrained Gaussian mixture through a smooth latent mapping fitted by
expectation-maximisation. `bayes-som` is closest to Utsugi's model. It differs in that
inference is fully Bayesian by Gibbs sampling, including the neighbourhood scale, it
supports sample weights and a two-layer stratified fit, it exposes the node correlation
for reuse in other models, and it runs on Spark with the same sampler. We are not aware of
an open implementation that combines these features or that implements the
metric-preservation distances of @valverde2023thesis.

We chose to build a new package rather than contribute to an existing one. The libraries
above are built around a deterministic update of the weights, so a sampler that keeps a
posterior over weights, memberships and the neighbourhood scale would replace their core
rather than extend it, and none of them shares one model between an in-memory and a Spark
implementation. The quality measures do not depend on the fitting method: they take node weights, grid
coordinates and winning nodes as plain arrays, so they also apply to maps fitted with
MiniSom or any other library, which is how the package's benchmarks use them.

# Software design

The model is written once, in `spec/MODELO.md`, and both implementations follow it. The
Gibbs sampler is split into the only step that touches the data, which computes
memberships and the sufficient statistics (weighted counts, sums and squared residuals per
node), and the remaining steps, which only involve matrices of size K × K for K nodes.
This split gives the Spark version for free: the data step is a `mapPartitions` followed by
a `treeReduce`, and the rest runs on the driver. The neighbourhood scale is sampled on a
fixed grid of values whose Cholesky factors are computed once. Initialisation on the plane
of the first two principal components fixes the orientation of the map and limits label
switching to the symmetries of the grid. Python is the reference implementation, and the
Scala test suite checks that, on the same data, purity and topology preservation stay
within fixed tolerances of the Python results. The metric-preservation distances are a
separate module that works with any fitted map, classical or Bayesian, so the two can be
compared on equal terms. Where the original definitions were ambiguous (shortest path
versus Kruskal's spanning tree, the norm used to compare distance matrices, the non-zero
self-distance of the image distance), the package offers each reading as an option and
documents the default.

# Research impact statement

The package provides the reference implementation for the following work:

- reproducible code for the simulation study of @valverde2021twolayer and chapter 5 of
  @valverde2023thesis, whose original code was not preserved. Re-running it with repeated
  seeds did not confirm the advantage of the two-layer map reported in the original table,
  which is the kind of check a public, tested implementation makes possible
  **[PENDIENTE: resultado con 20 repeticiones de B06]**;
- a preprint on stochastic variational inference for the Bayesian SOM
  **[PENDIENTE: cita arXiv]**;
- two methodological articles, on the two-layer model and on measuring metric preservation,
  whose experiments are run with this package **[PENDIENTE: citas arXiv]**;
- a case study on churn in the public KKBox subscription data, where the node correlation is
  the prior of a hierarchical model of discount effects
  **[PENDIENTE: enlace a resultados publicados]**.

**[PENDIENTE: uso por terceros, si lo hay: issues o PR externos, cursos, proyectos.]**

# Related publications

The articles listed above are in preparation by the same authors. They report research
results obtained with the package; this paper describes only the software.

# AI usage disclosure

Generative AI was used in this submission. Claude Opus 5.5 (Anthropic) wrote the first
version of the Python and Scala code, the tests, the documentation and a draft of this
paper, from a model specification and a reading of the authors' earlier unpublished
draft and thesis. The authors reviewed, modified and validated all of it. **PENDIENTE:
los autores deben revisar el código y el texto antes de enviar y confirmar aquí, con sus
palabras, qué han revisado y cómo.**

# Acknowledgements

PENDIENTE.

# References
