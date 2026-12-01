# SyncEM

Predict and fit channel-integrated synchrotron Stokes spectra from electron
populations with JAX and Equinox.

[Quickstart](quickstart.md) · [Install SyncEM](installation.md)
· [Reproduce the paper](installation.md#paper-reproduction)

(four-explicit-operations)=
## Package architecture

Build a spectral basis for your observing channels and population model.
Use the basis with lattice moments to predict spectra, or with observations
to infer population parameters.

```{raw} html
<a class="architecture-link" href="_static/architecture/spectral-basis.html">
  <span class="architecture-flow" aria-hidden="true">
    <span class="architecture-node">
      <strong>Model inputs</strong>
      <span>Population and lattice</span>
      <span>Kernel and channels</span>
    </span>
    <span class="architecture-arrow"></span>
    <span class="architecture-node architecture-basis">
      <strong>Reusable spectral basis</strong>
      <span>SpectralBasis + ColumnMap</span>
    </span>
    <span class="architecture-arrow"></span>
    <span class="architecture-branches">
      <span class="architecture-node">
        <strong>Predict</strong>
        <span>Stokes spectra and error ledger</span>
      </span>
      <span class="architecture-node">
        <strong>Fit</strong>
        <span>Moments or population parameters</span>
      </span>
    </span>
  </span>
  <span class="architecture-action">Open the interactive architecture map <span aria-hidden="true">→</span></span>
</a>
```

[Architecture and data model](concepts/architecture.md) · [Error ledger](concepts/error_ledger.md)

(where-to-start)=
## Choose a modelling task

- [Build and reuse a spectral basis](guide/moment_lattice.md) for repeated predictions.
- [Fit moments or population parameters](guide/fitting.md) to Stokes observations.
- [Combine harmonic and continuum emission](guide/two_regime.md) with the two-regime model.
- [Include Faraday rotation](guide/faraday.md) from foreground screens or mixed emission.

**Companion paper.** Zheng Zhang, Jens Chluba, and Robert Watson (2026).
*A statistical framework for the modelling of synchrotron emission*.
[arXiv:2611.41134](https://arxiv.org/abs/2611.41134) · [BibTeX](scope.md#citation-and-license)

[GitHub](https://github.com/zzhang0123/syncem) · [Releases](https://github.com/zzhang0123/syncem/releases)

```{toctree}
:hidden:
:maxdepth: 4

start
concepts/index
guide/index
reference
project
```
