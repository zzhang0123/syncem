# SyncEM

GitHub: <https://github.com/zzhang0123/syncem> · Releases: <https://github.com/zzhang0123/syncem/releases>

SyncEM is a JAX and Equinox package for differentiable synchrotron kernels,
finite-moment spectral bases, and statistical spectral inference accompanying
*A statistical framework for the modelling of synchrotron emission* (Zhang, Chluba & Watson).

## Four explicit operations

The package separates four modelling steps rather than collapsing them into one
opaque prediction:

1. **Physical kernel approximation**: discrete finite-$\gamma$ harmonics or the ultra-relativistic continuum kernel.
2. **Finite basis expansion**: per-cell local polynomials, Legendre angular projections, azimuth harmonics, and Faraday phase series.
3. **Statistical closure**: declared distributions, conditional laws, symmetries, or free moment coordinates.
4. **Numerical solution**: quadrature, differentiation, and linear or nonlinear inference.

Every forward prediction and fit reports a typed error ledger. Passing a kernel
or regression test does not certify a Galactic foreground model at 21-cm
precision. All relevant physical, tail, and modelling discrepancies must be
propagated to the target scientific quantity.

## Where to start

| Goal | Recommended entry point |
| --- | --- |
| Install and run the test suite | [Installation](installation.md) |
| Run a first prediction and spectral fit | [Quickstart](quickstart.md) |
| Understand `d = X~ S L(theta) c` and error kinds | [Architecture and data model](concepts/architecture.md), [Error ledger and defaults](concepts/error_ledger.md) |
| Build general spectral bases on cells and lattices | [Spectral bases and moment lattices](guide/moment_lattice.md) |
| Fit free moments, families, or non-negative cells | [Fitting and inference](guide/fitting.md) |
| Reproduce the manuscript's two-regime model ($\gamma = 300$ switch) | [Two-regime spectra and fits](guide/two_regime.md) |
| Model external or conditional Faraday screens | [Faraday rotation and screens](guide/faraday.md) |
| Evaluate high-order finite-$\gamma$ harmonic channels | [High-order finite-$\gamma$ harmonics](guide/high_order_harmonic.md) |
| Use single-electron kernels or exploratory radiative transfer | [Harmonic radiation](guide/radiation.md), [Fixed-harmonic contractions](guide/fixed_harmonic.md), [Radiative transfer](guide/transfer.md) |
| Maintain or migrate v0.7.10 single-reference code | [`syncem.model` guide](guide/model.md), [Identifiable SED fits](guide/reconstruction.md) |

```{toctree}
:maxdepth: 2
:caption: Start here

installation
quickstart
```

```{toctree}
:maxdepth: 2
:caption: Core concepts

concepts/architecture
concepts/error_ledger
```

```{toctree}
:maxdepth: 2
:caption: User guides

guide/moment_lattice
guide/fitting
guide/two_regime
guide/faraday
guide/high_order_harmonic
```

```{toctree}
:maxdepth: 2
:caption: Low-level modules and v0.7.10

guide/radiation
guide/fixed_harmonic
guide/transfer
guide/model
guide/reconstruction
```

```{toctree}
:maxdepth: 1
:caption: Design and reference

design/architecture
DESIGN
design/model_acceptance
api/index
scope
changelog
```
