# Two-regime synchrotron spectra and fits

The 0.9 two-regime layer (`se.RegimeBasis` and `syncem.paper`) joins discrete
finite-$\gamma$ harmonic kernels at low Lorentz factor with the leading
continuum kernel at high Lorentz factor, sharing one physical population
declaration and one set of observing channels.

## Regime partition and conventions

| Property | Harmonic branch ($\gamma < \gamma_{\text{switch}}$) | Continuum branch ($\gamma \ge \gamma_{\text{switch}}$) |
| --- | --- | --- |
| Default switch | $\gamma_{\text{switch}} = 300$, floor $\gamma_{\min} = 100$ | Point mass at $\gamma = 300$ belongs here |
| Stokes components | $I$, $Q$, $U$ | $I$, $Q$, $U$ |
| Provider coordinates | Physical $(\gamma, B, \text{depth})$ cells + Legendre cosines | Log critical frequency $\ln \nu_c$ cells + optional depth |
| Default physical fit cells | 2 energy cells below 300 | 19 energy cells above 300 |

- **`source_columns`**: reports the physical electron columns below and above
  the switch whenever population pairing is checked.
- **Preserved amplitudes**: the `syncem.paper.population` presets extend the
  electron density down to $\gamma_{\min} = 100$ while keeping the original
  density amplitudes. The unit-column convention refers to the interval above
  $\gamma = 300$.
- **Continuum weighting**: continuum response moments carry a transverse-field
  weight, so their zeroth moments have a different normalisation from physical
  electron columns.

## Paper presets: predict and fit on physical energy cells

`syncem.paper.population`, `syncem.paper.regime_basis`, and
`syncem.paper.energy_basis` reproduce the two-regime setup of Section 5 in
Zhang, Chluba & Watson:

```python
import syncem as se

channels = se.Channels.log(0.2, 8.0, 8, unit="GHz", half_width=0.2, n_nu=48)
source = se.paper.population("E2")
response = se.paper.regime_basis("E2", channels, check=False)
truth = response.predict(source, check=True)

physical = se.paper.energy_basis(response, source)
data = se.StokesData(
    channels, stokes=truth.stokes, sigma=0.01 * truth.I[:, None], unit="cgs"
)
fit = se.fit(source.replace(gamma=se.FreeMoments()), data, basis=physical)

print(truth.plan.source_columns)
print(fit.predict().to("Jy/sr").table())
```

This example feeds noiseless synthetic spectra with a 1% assigned uncertainty
into `se.fit`. The same `physical` basis works unchanged with measured Stokes
observations.

## Custom builds and conditional Faraday screens

Use `se.RegimeBasis.build` for custom channels, populations, and lattices. A
depth law may depend on physical energy, field strength, pitch, or viewing
cosine. Both branches apply the screen at the emission frequency before band
averaging. An independent foreground can also be passed through `phase=`.

```python
import jax.numpy as jnp
import syncem as se

def screen(gamma):
    mean = 8.0 + 0.1 * jnp.log(gamma.value / 300.0)
    return se.CumulantScreen(jnp.array([mean, 0.25, 0.02, 0.0]), tau_max=1.0)

source = se.Population(
    gamma=se.PowerLaw(2.6, lo=200.0, hi=5000.0, column=1.0),
    B="5 uG",
    eta=0.25,
    mu=se.Isotropic(),
    phi=se.AzimuthFactor(0.4),
    depth=se.Conditional(screen),
)
channels = se.Channels.at([0.65, 1.2, 2.0], unit="GHz", half_width=0.08, n_nu=24)
harmonic = se.Lattice(gamma=se.Cells.log(200.0, 300.0, 2), phi=se.AzimuthHarmonic())
continuum = se.Lattice(
    nu_c=se.Cells.log(1e6, 1e9, 8, unit="Hz"), phi=se.AzimuthHarmonic()
)

response = se.RegimeBasis.build(
    source, channels, harmonic=harmonic, continuum=continuum, check=False
)
spectrum = response.predict(source, check=False)
```

Constraints on conditional screens in `RegimeBasis`:

- The conditional screen must be a **leaf** (no other law may depend on `depth`).
- Reduced $\ln \nu_c$ moments alone cannot determine a screen that varies along
  points sharing the same critical frequency. For a linear fit with a fixed
  screen law, build the physical-cell view via
  `se.paper.energy_basis(response, source, energy_cells)` and pass it to
  `se.fit`.

## Channel coverage and accuracy checks

- **Finite-width channels required**: the integer harmonic sum evaluates the
  response at discrete line frequencies, while the dense harmonic route uses
  smooth bump channels.
- **32-spacing continuum condition**: for paired continuum populations, each
  channel's support must span at least 32 harmonic spacings on the checked
  physical nodes.
- **Refinement checks**:
  - `regime_basis(..., check=True)` compares harmonic columns under a finer
    quadrature and interpolation rule.
  - `response.predict(source, check=True)` checks population pairing by
    doubling quadrature nodes.
  - Both checks are recorded as numerical `estimate` terms. Errors in the
    physical kernel approximation and finite-cell representation stay
    `unbounded` until compared against an appropriate reference.

For single-kernel workflows, see [Spectral bases and moment lattices](moment_lattice.md).
For phase-domain conventions, see [Faraday rotation and screens](faraday.md).
