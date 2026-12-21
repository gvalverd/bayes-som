# Measuring how well a map preserves distances

!!! note
    The examples continue those of the [quick start](quickstart.md) (`rng`, `x` and `som`).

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
