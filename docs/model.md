# How it works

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
