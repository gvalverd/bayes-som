---
title: 'bayes-som: Bayesian one- and two-layer self-organizing maps with soft membership, neighbourhood priors and out-of-distribution scores, in Python and Apache Spark'
tags:
  - Python
  - Scala
  - Apache Spark
  - self-organizing maps
  - Bayesian inference
  - Gibbs sampling
  - topology preservation
authors:
  - name: Gabriel Valverde Castilla
    orcid: 0000-0000-0000-0000   # PENDIENTE: ORCID de Gabriel
    affiliation: 1
  # PENDIENTE (decisión D2): José Mira McWilliams, si acepta figurar como autor
  # - name: José Mira McWilliams
  #   orcid: 0000-0000-0000-0000
  #   affiliation: 2
affiliations:
  - name: Independent researcher, Madrid, Spain   # PENDIENTE: afiliación que quiera usar Gabriel
    index: 1
  # - name: Universidad Politécnica de Madrid, Spain
  #   index: 2
date: 6 December 2026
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

General-purpose SOM libraries in Python such as MiniSom [@vettigli2018minisom] and
Somoclu [@wittek2017somoclu] implement the classical online or batch algorithms
efficiently, including GPU and cluster versions in the latter, but they return point
estimates. Probabilistic alternatives exist. @utsugi1997 placed a Gaussian smoothness prior
on the reference vectors and selected hyperparameters by evidence maximisation, and the
generative topographic mapping [@bishop1998gtm], available in Python through `ugtm`,
defines a constrained Gaussian mixture through a smooth latent mapping fitted by
expectation-maximisation. `bayes-som` is closest to Utsugi's model. It differs in that
inference is fully Bayesian by Gibbs sampling, including the neighbourhood scale, it
supports sample weights and a two-layer stratified fit, it exposes the node correlation
for reuse in other models, and it runs on Spark with the same sampler. We are not aware of
an open implementation that combines these features or that implements the
metric-preservation distances of @valverde2023thesis.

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

The package is new, and its impact so far is limited to the authors' work. It is used as a
component of an open, agent-orchestrated case study on subscription churn, and it provides
reproducible code for the simulation study of @valverde2021twolayer and chapter 5 of
@valverde2023thesis, whose original Scala code was not preserved. A first re-run with three
repetitions does not confirm the advantage of the two-layer map reported in the original
table, which shows why a public, tested implementation is needed. A benchmark against
MiniSom and a Gaussian mixture with 20 repetitions per configuration is part of the
release plan.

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
