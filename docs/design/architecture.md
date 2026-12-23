# 0.8 and 0.9 architecture overview

This page summarises the design of the top-level 0.8 spectral-basis layer and
the 0.9 two-regime extension. The
[design index](https://github.com/zzhang0123/syncem/tree/main/design)
links to the specifications, design decisions and archived experiments.

The [home page](../index.md#package-architecture) links to the Archify view of
the spectral-basis workflow. The checked-in JSON source and HTML output live
beside each other in `docs/_static/architecture/`. Generate the HTML with Archify
from the repository root:

```bash
ARCHIFY_UPDATE_CHECK_DISABLED=1 node /path/to/archify/bin/archify.mjs deliver \
  architecture docs/_static/architecture/spectral-basis.json \
  docs/_static/architecture/spectral-basis.html --quality showcase
```

The Sphinx build loads the viewport and Read the Docs menu integrations in the
published copy. The overflow check measures the viewer height, and content
below it remains accessible by scrolling. The checked-in export comes directly
from Archify.

## Design principles

1. **Variable symmetry**: the engine treats all kernel variables (`gamma`, `B`,
   `mu`, `eta`, `phi`, `depth`) uniformly. Any variable may be resolved on a
   lattice or averaged into basis columns, and custom kernels declared with
   `@se.kernel` reuse the same lattices, populations, and estimators.
2. **Spectral-basis normal form.** The channel model
   $d_{\mathrm{model}} = \tilde{X}(\theta_b)\, S\, L(\theta)\, c$ separates
   basis construction ($\tilde{X}$), static column selection ($S$), and moment
   evaluation ($L(\theta)\,c$). A `Ray` prediction with neither a lattice nor a
   basis uses direct integration.
3. **Honest defaults and typed errors**: every automatic default is tagged
   `[default]` and refused under `strict=True`. Unchecked or external error
   sources stay `unbounded` in the typed `Ledger`.
4. **No new native code**: the 0.8 and 0.9 layers run on Python, JAX, Equinox,
   NumPy, and lazily imported SciPy (`design/0.8/NATIVE.md`).

## Layer boundaries (0.8)

| Layer | Subpackages | Responsibility |
| --- | --- | --- |
| Values & units | `syncem.values`, `syncem.units`, `syncem.records` | `Spectrum`, `Observable`, `ErrorTerm`, `Ledger`, `Quantity`, typed errors |
| Base model | `syncem.base` | `Kernel` protocol, `ContinuumKernel`, `HarmonicKernel`, `HybridKernel`, `@se.kernel`, `Channels`, `PhaseLaw`, capabilities |
| Distributions & populations | `syncem.distributions`, `syncem.population` | Built-in laws, `Conditional`, `Free`, `@se.family`, `Population`, `Samples`, `Ray`, `FreeMoments`, `NonNegativeCells`, pairing quadrature |
| Lattice | `syncem.lattice` | `Cells`, `CellTable`, `Lattice`, `Legendre`, `AzimuthHarmonic`, `AzimuthFourier`, `MomentIndex`, `Moments` |
| Planning & engine | `syncem.planning`, `syncem.engine` | Role/route resolution, `SpectralBasis`, `BasisSum`, direct integration, bounded-memory stage cache |
| Fitting & front door | `syncem.fitting`, `syncem.front`, `syncem.results`, `syncem.paper` | `StokesData`, `UPRE`/`Rank`/`FullRank`, `Problem`, free/family/NNLS/bilinear fits, `RegimeBasis`, `syncem.paper` presets |

## Two-regime architecture (0.9)

`RegimeBasis` partitions the physical electron measure at $\gamma_{\text{switch}}$
(default `300`, with paper floor $\gamma_{\min} = 100$):

- **Below $\gamma_{\text{switch}}$ (harmonic branch)**: builds physical
  $(\gamma, B, \text{depth})$ cells and Legendre cosine projections using
  host-side real-order Bessel line powers. Channels with few lines sum positive
  integer orders, while dense smooth channels use an Euler-Maclaurin or
  change-of-variable route.
- **At and above $\gamma_{\text{switch}}$ (continuum branch)**: enforces
  beaming ($\mu = \eta$) and pushes the measure forward into log critical
  frequency $\ln \nu_c$ (with optional depth), requiring at least 32 harmonic
  spacings across each channel on checked physical nodes.
- **Physical-cell inverse views**: `syncem.paper.energy_basis` maps physical
  energy-cell moments into both provider bases (default 2 cells below 300 and
  19 above 300) so free, regularised, non-negative, and family fits share one
  physical parameter space and consistent minimum-norm weights.
- **Conditional Faraday screens**: an unresolved leaf depth law conditioned on
  emitting coordinates is evaluated at the emission frequency on both branches
  before band averaging.

## Preserved v0.7.10 design

The `syncem.model` subpackage preserves its v0.7.10 interface and numerical
behaviour (with an opt-in `ContinuumKernel(pitch="joint")` extension). Its
detailed design specification is in [the `syncem.model` design document](../DESIGN.md),
and its historical v0.2 to v0.4 acceptance record is archived in
[the `syncem.model` acceptance record](model_acceptance.md).
