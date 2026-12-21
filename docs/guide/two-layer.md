# Two-layer maps for rare strata

!!! note
    The examples continue those of the [quick start](quickstart.md) (`rng`, `x` and `som`).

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
