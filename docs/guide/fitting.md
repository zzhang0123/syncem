# Fitting and inference

SyncEM fits channel Stokes observations to linear moments, parametric density
families, or non-negative cell weights on a shared `SpectralBasis`.

## Preparing observations (`StokesData`)

Package observed channel Stokes arrays and per-channel uncertainties into
`se.StokesData`. Use `.withhold(...)` to hold out validation channels from both
the fit and rank selection:

```python
import syncem as se

channels = se.Channels.log(0.2, 8.0, 16, unit="GHz", half_width=0.2)
population = se.paper.e1()
lattice = se.Lattice(gamma=se.paper.cells(order=2))
basis = se.spectral_basis(population, channels, lattice=lattice)
spectrum = basis.predict(population).to("Jy/sr")

data = se.StokesData(
    channels,
    I=spectrum.I,
    Q=spectrum.Q,
    U=spectrum.U,
    unit=spectrum.unit,
    sigma=0.01 * spectrum.I[:, None],
).withhold([1, 5, 9, 13])
```

For synthetic mock data with Gaussian noise, `se.StokesData.simulate(truth,
noise=0.01, key=...)` generates a noisy dataset directly from a `Spectrum`.

## Estimator summary

The statistical declaration on `Population` selects the estimator automatically:

| Declaration | Estimator | Rank or regularisation |
| --- | --- | --- |
| `se.FreeMoments()` | Linear whitened SVD | `se.UPRE()` (default), `se.Rank(r)`, or `se.FullRank()` |
| `se.FreeMoments("gamma", "B")` | Linear whitened SVD on joint columns | Same rank selectors |
| Two independent `FreeMoments` groups | Bilinear variable projection | UPRE counts $R + \dim \theta$ |
| Family with `se.Free(...)` on resolved axis | Separable bounded nonlinear least squares (`trf`, multistart) | Amplitude solved in closed form |
| Family with `se.Free(...)` on averaged axis | Basis-parametric outer fit with finite-difference Jacobian | Updates basis per $\theta_b$ |
| `se.NonNegativeCells(point_masses=...)` | Non-negative least squares (NNLS) | Penalty $\alpha$ chosen by UPRE |

## 1. Free-moment fits

Replace the unknown axis with `se.FreeMoments()` and call `se.fit`:

```python
unknown = population.replace(gamma=se.FreeMoments())
result = se.fit(unknown, data, basis=basis)
print(result)

pred = result.predict(channels)
```

Key properties of a free-moment fit:

- **Retained combinations**: the fit estimates only the retained SVD directions
  of lattice moments. Its minimum-norm completion depends on the lattice
  reference weights.
- **Unconstrained fraction**: `pred.unconstrained` measures how much a
  prediction row lies outside the retained directions. Its units are
  dimensionless and differ from flux and flux uncertainty.
- **Extrapolation coverage**: when using a default lattice (no explicit
  `lattice=` or `basis=`), pass `predict=target_channels` to `se.fit` so the
  automatic energy grid covers the extrapolation band.
- **Priors**: attach Gaussian priors via `se.FreeMoments(prior=se.Normal(0, s))`
  or `se.Free(2.6, prior=se.Normal(2.6, 0.3))`. Moments fitted with a prior
  carry origin `penalised`.

## 2. Parametric families and compressed fits

Use built-in families (`PowerLaw`, `BrokenPowerLaw`, `PowerLawMixture`,
`AgedPowerLaw`) with `se.Free(...)` parameters, or define a custom family with
`@se.family`:

```python
sbpl = se.BrokenPowerLaw(
    index1=se.Free(2.0, bounds=(0.0, 7.0)),
    index2=se.Free(3.2, bounds=(0.0, 7.0)),
    gamma_break=se.Free(7800.0, bounds=(100.0, 3e5), log=True),
    smoothness=2.0,
    lo=300.0,
    hi=2.9626e6,
)
fit_family = se.fit(population.replace(gamma=sbpl), data, basis=basis)
```

A specified family on the same fixed basis can also be fitted directly to the
compressed retained combinations of a free-moment fit by passing
`data=result.retained`.

## 3. Non-negative cell fits

`se.NonNegativeCells(point_masses=17)` represents the unknown distribution by
non-negative point masses inside the cells without rebuilding the spectral
basis:

```python
fit_nn = se.fit(
    population.replace(gamma=se.NonNegativeCells(point_masses=17)),
    data,
    basis=basis,
)
```

Non-negative fits support `profile_max` for upper-envelope profiling and noise
resampling for empirical uncertainty spreads.

## 4. Differentiable likelihoods (`se.problem`)

For custom optimisers, Hamiltonian Monte Carlo, or Fisher-matrix studies,
`se.problem` exposes a JAX-differentiable likelihood on a fixed spectral basis
for both free moments and primary families:

```python
prob = se.problem(unknown, data, basis=basis)
```

`Problem` provides `log_likelihood`, `log_prob`, `profiled`, `constrain`,
`unconstrain`, and `solve`.

## 5. Conditional laws on unknown parents

When a resolved child variable has a specified `Conditional` law depending on
unknown parent moments, `se.fit` contracts the joint basis onto the parent
lattice:

- `conditional_truncation_bound()` gives the contraction error envelope per
  unit positive parent column for finite cells and normalised conditional
  probability laws, using the joint basis polynomial as the reference.
- `conditional_truncation()` samples the residual on a parent grid.
- The ledger labels the residual evaluated at inferred parent cell masses as an
  `estimate` because the true source error depends on the unknown true cell
  masses.

## 6. Comparing and saving fits

Compare multiple fits evaluated on the same data with `se.compare`:

```python
print(se.compare(result, fit_family, fit_nn))
```

Save fitted coordinates and diagnostics to disk with `result.save(path)`.
