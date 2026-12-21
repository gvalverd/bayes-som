# Tutorial: customers of a subscription service

This tutorial walks through a complete analysis on the synthetic subscription panel of
`bayessom.datasets`: segmenting customers by behaviour, finding a small group at risk,
flagging customers unlike any seen before, and estimating churn per segment while
borrowing strength from similar segments. The data are synthetic and the true structure
is known, so every result can be checked against it.

It takes about a minute on a laptop.

## The data

```python
import numpy as np
from bayessom import BayesSOM, TwoLayerBayesSOM
from bayessom.datasets import make_subscription_panel

panel = make_subscription_panel(n=4000, seed=0, n_novel=40)

len(panel)            # 4040 customers: 4000 ordinary and 40 of an unseen profile
panel.feature_names   # ('tenure_months', 'plan_days', 'list_price', 'paid_ratio', ...)
```

Each row is a customer of a music-streaming subscription with the structure of the KKBox
churn data: type of plan, payments, cancellations and listening in the last 30 days. Plan
types come in strata of very different size (2,816 monthly plans with automatic renewal,
658 without it, 566 long plans). About 8 % of customers leave.

The panel also carries the truth that a real data set would not: each customer's latent
`profile`, the flag `is_rare` for the 81 *paying inactives* (they keep paying but have
almost stopped listening, a group with a high hidden risk of leaving), and `is_novel` for
40 accounts that play music around the clock and skip almost every song, a profile absent
from the rest of the data.

With your own copy of the KKBox files, `bayessom.datasets.load_kkbox(folder)` returns the
same structure from the real data.

## Which variables go into the map

The map works best on variables that describe **behaviour** and vary continuously. The
descriptors of the plan (`plan_days`, `list_price`, `auto_renew`) take a handful of values;
put them in strata instead (see the last section). Kept inside the map, they make the
lower tail of the predictive density depend on a few unusual plans, and the threshold for
unseen profiles becomes unstable from one run to another.

```python
behaviour = ["tenure_months", "paid_ratio", "active_days",
             "hours_log", "completed_share", "unique_songs_log"]
cols = [panel.feature_names.index(c) for c in behaviour]

known = ~panel.is_novel                 # fit on the ordinary customers only
x = panel.x[known][:, cols]
x_novel = panel.x[panel.is_novel][:, cols]
churn = panel.churn[known]
rare = panel.is_rare[known]
stratum = panel.stratum[known]
```

## Segmenting customers

```python
som = BayesSOM(rows=8, cols=8, random_state=0).fit(x)
node = som.predict(x)
```

## Finding the small group at risk

A segment is useful if it groups customers who behave alike. Here we check whether the
paying inactives, 2 % of the customers, get segments of their own:

```python
K = som.weights_mean_.shape[0]
size = np.bincount(node, minlength=K)
rare_share = np.bincount(node, weights=rare, minlength=K) / np.maximum(size, 1)
rare_nodes = np.flatnonzero(rare_share > 0.5)       # segments where they are the majority

rare[np.isin(node, rare_nodes)].sum() / rare.sum()   # about 0.83
```

Most of them land in a few segments where they are the majority. Their prototypes show
why, with the posterior standard deviation telling how much to trust each one:

```python
som.weights_mean_[rare_nodes][:, 2:4]   # active days and log hours: close to zero
som.weights_sd_[rare_nodes][:, 2:4]     # small segments have wide posteriors
```

The largest of these segments (92 customers) has a prototype with almost no listening and
a small standard deviation; the smallest ones have standard deviations above one day of
activity, a warning that they rest on very few customers.

## Flagging customers unlike any seen before

The 40 round-the-clock accounts were not used to fit the map. A classical SOM would assign
each one to its closest segment without warning. The posterior predictive density flags
them:

```python
som.unknown_profile(x_novel).mean()   # 1.0: all 40 flagged
som.unknown_profile(x).mean()         # about 0.01, by construction of the threshold
```

The threshold is the 1 % quantile of the density on the training customers
(`unknown_quantile`), so about 1 % of ordinary customers are flagged too.

## Churn per segment, borrowing from similar segments

Small segments give noisy churn rates: a segment of two customers who both stayed shows a
rate of 0 %. `node_correlation()` returns the estimated correlation between segments on the
map. Used as a prior, it pulls each segment's estimate towards its neighbours in
proportion to how little data it has. A simple Gaussian version on the log-odds scale:

```python
rate = np.bincount(node, weights=churn, minlength=K) / np.maximum(size, 1)
p = np.clip(rate, 0.01, 0.99)
y = np.log(p / (1 - p))                               # observed log-odds per segment
noise = 1.0 / np.maximum(size * p * (1 - p), 1e-3)    # their sampling variance
mu = np.average(y, weights=size)
cov = np.var(y[size >= 30]) * som.node_correlation()  # prior: correlated segments

shrunk = mu + cov @ np.linalg.solve(cov + np.diag(noise), y - mu)
shrunk_rate = 1 / (1 + np.exp(-shrunk))

small = np.argsort(size)[:3]
size[small], rate[small], shrunk_rate[small]
# segments of 1-2 customers: observed 0 %, estimated 5-16 % depending on their neighbours
shrunk_rate[rare_nodes]                                # 15-26 %, against 8 % overall
```

In a full model the same matrix would be the covariance of segment effects, for example
`pm.MvNormal("effect", mu=0, cov=sigma**2 * som.node_correlation())` in PyMC.

## Strata: a map per type of plan

`TwoLayerBayesSOM` fits a first map within each type of plan and a final map on their
prototypes, each type of plan carrying the same total weight. Every customer then gets a
hierarchical label:

```python
two = TwoLayerBayesSOM(first={"rows": 5, "cols": 5},
                       second={"rows": 8, "cols": 8}).fit(x, stratum)
labels = two.predict_hierarchical(x, stratum)
labels.stratum[:3], labels.node1[:3], labels.node2[:3]
```

The second layer only separates strata whose customers behave differently. In this panel
the behaviour of the three plan types overlaps a lot, so they share most nodes of the
final map. The two-layer map pays off when a small stratum has a behaviour of its own
that a single map would absorb into a large neighbour; see
[Two-layer maps](two-layer.md).

## What the truth says

Because the data are synthetic, the conclusions can be checked:

- the paying inactives have a true churn probability of about 40 % without discount, and
  the two segments that hold most of them have the highest estimated churn of the map
  (26 %, against 8 % overall). The estimate is lower than the truth because those
  segments also hold light listeners;
- the round-the-clock accounts are a profile the generator never produces for ordinary
  customers, and all of them are flagged;
- `panel.discount_effect` holds the true effect of a discount on the log-odds of leaving
  for each profile (from −0.1 for heavy listeners to −1.2 for paying inactives), to
  check any estimate of heterogeneous discount effects built on the segments.
