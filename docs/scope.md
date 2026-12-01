# Scope, module boundaries, and citation

## Module boundaries

| Layer | Modules | Output and responsibility |
| --- | --- | --- |
| Top-level 0.8/0.9 interface | `syncem` front door (`base`, `distributions`, `lattice`, `population`, `planning`, `engine`, `fitting`, `front`, `values`, `records`, `results`, `units`, `paper`) | General multi-cell `SpectralBasis`, two-regime `RegimeBasis`, physical electron columns, unit-area channels, typed `Ledger`, and linear/family/NNLS/differentiable fits |
| Shared constants | `syncem.constants` | SI-to-CGS physical constants aligned with the manuscript |
| Numerical special functions | `syncem.bessel`, `syncem.ultrarel` | Bessel $J_n$, modified $K_\nu$, continuum $F(x), G(x)$, derivatives, and finite integral tail bounds |
| Single-electron response | `syncem.stokes`, `syncem.sed`, `syncem.derivatives` | Declared normalisation and coordinates for Schott harmonics and power-law continuum emissivity |
| Fixed-harmonic contractions | `syncem.expansion`, `syncem.cumulants` | Local quadratic Taylor and mixed-moment averages without automatic positive-PDF closure |
| Faraday rotation | `syncem.rm`, `syncem.faraday` | Discrete external screens, practical path-depth preprocessing, and mixed emission-rotation contractions |
| Exploratory radiative transfer | `syncem.kirchhoff`, `syncem.conversion`, `syncem.transfer`, `syncem.los_moments`, `syncem.magnus`, `syncem.solutions` | Self-absorption, cold-plasma rotation/conversion, augmented slab exponentials, Magnus order 1 and 2, and analytic limits |
| Preserved v0.7.10 single-reference layer | `syncem.model`, `syncem.model.fit` | Single-reference channel-integrated Stokes bases, `ErrorBudget`, `ParameterMap` assumptions, linear/BFGS/nodal fits, and identifiable-combination reduction |
| Verification and studies | `tests/`, `scripts/`, `derivation/`, `studies/classical-models/` | Independent SciPy/analytic/finite-difference oracles, Wolfram symbolic checks, and manuscript Sec. 5 study scripts |

## Scientific scope and compatibility

- **Main paper vs. exploratory modules**: the main paper covers radiation
  kernels, population averages, moment and cumulant representations, error
  control, internally mixed emission with pure Faraday rotation, and external
  screens as a special case. General ordered radiative transfer, Magnus
  expansions, absorption and Faraday conversion, and 21-cm demonstrations are
  exploratory modules outside that core scope.
- **Companion validation repository**: the positive finite-cumulant PDF
  reconstruction and independent 21-cm foreground assessment reside in the
  manuscript repository's `validation/` directory and do not import SyncEM.
- **What passing tests mean**: passing kernel, oracle, or regression tests does
  not establish a Galactic foreground error budget at 21-cm precision.
  Angular, field, energy-tail, plasma, and instrumental discrepancies remain
  inputs to scientific sufficiency.
- **Identifiability**: `se.fit` and `syncem.model.fit.fit_combinations` report
  which linear combinations of truncated moments a given dataset constrains.
  Non-parametric identifiability of the full underlying population density is
  not established by a small spectral residual.
- **Legacy sign and factor fixes**: the v0.2+ physics audit corrected signed
  Stokes $Q$, Faraday conversion sign/factor/axis conventions, fixed-$B$
  physical derivatives, and the $\frac{1}{2}\sin\theta$ viewing-angle average
  in absolute power-law emissivity. Dimensionless harmonic defaults remain
  preserved.

## Citation and license

Please cite the companion paper if you use SyncEM in your research.

Zheng Zhang, Jens Chluba, and Robert Watson (2026).
*A statistical framework for the modelling of synchrotron emission*.
[arXiv:2611.41134](https://arxiv.org/abs/2611.41134).

```bibtex
@misc{zhang2026synchrotron,
  author        = {Zhang, Zheng and Chluba, Jens and Watson, Robert},
  title         = {A statistical framework for the modelling of synchrotron emission},
  year          = {2026},
  eprint        = {2611.41134},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.CO},
  url           = {https://arxiv.org/abs/2611.41134}
}
```

SyncEM is released under the MIT License. See
[LICENSE](https://github.com/zzhang0123/syncem/blob/main/LICENSE).
