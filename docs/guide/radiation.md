# Harmonic radiation and derivatives

`syncem.stokes`, `syncem.derivatives`, `syncem.bessel`, `syncem.ultrarel`, and
`syncem.sed` provide single-electron synchrotron kernels and their derivatives
in JAX.

## Single-electron harmonic Stokes and derivatives

```python
from syncem.stokes import stokes_harmonic
from syncem.derivatives import derivative_spectra

I, Q, V = stokes_harmonic(10, 5.0, 0.785, 1.047, B=5e-6)
value, gradient, hessian = derivative_spectra(10, 5.0, 0.785, 1.047, B=5e-6)
```

### Physical units and basis conventions

- **Magnetic field and power**: `B` is in Gauss. Harmonic power is per source
  time in $\text{erg}\,\text{s}^{-1}\,\text{sr}^{-1}$.
- **Physical reference**: vacuum radiation from a prescribed helical orbit, not
  a plasma-corrected or self-consistent particle trajectory.
- **Dimensionless fallback**: omitting `B` preserves the legacy dimensionless
  normalisation. Differentiating that normalised response is a distinct
  operation because physical fixed-$B$ energy derivatives include the
  Lorentz-factor dependence of the gyrofrequency.
- **Fixed harmonic vs. fixed frequency**: these functions return fixed-harmonic
  quantities. Fixed-frequency channel predictions must also account for moving
  harmonic line positions and a declared frequency response (handled by
  `SpectralBasis`, `RegimeBasis`, and `syncem.model`).
- **Stokes basis**: the natural basis defines $Q = \parallel - \perp$ relative
  to the projected magnetic field and
  $V = -2\,\mathrm{Im}(E_\parallel E_\perp^*)$. For sky azimuth $\phi$,
  $Q_{\text{sky}} = Q \cos(2\phi)$ and $U_{\text{sky}} = Q \sin(2\phi)$.
- **Viewing-axis limit and circular polarisation**: the recurrence handles the
  $\theta \to 0$ viewing-axis limit. Isotropic electron pitch angles alone do
  not force Stokes $V$ to vanish.

## Continuum power-law emissivity

`syncem.sed.power_law_emissivity_abs(..., theta=...)` evaluates the analytic
directional ordered-field continuum emissivity of an isotropic-pitch power-law
electron distribution. Leaving `theta=None` (the default) additionally
averages over viewing directions or random field axes with the normalised
$\frac{1}{2}\sin\theta$ measure. Isotropic electron pitch angles alone do not
perform that viewing-direction average.

## Numerical notes: Bessel and continuum functions

### Integer Bessel $J_n(x)$ (`syncem.bessel`)

- Uses a periodic contour-shifted integral to resolve exponentially small
  values. A concrete harmonic sets its static resolution, defaulting to `2048`
  nodes for traced orders (`bessel_jn(..., n_nodes=...)`).
- `bessel_jn` returns `NaN` rather than an aliased value when
  $n + |x| > n_{\text{nodes}}/2$, or for negative or non-integral $n$.
- `bessel_jn_neighbours(n, x)` evaluates $J_{n-1}$, $J_{n+1}$, and $J_n'$ on
  the order-$n$ contour. Because it requires $J_{n+1}$, it returns `NaN` for
  $n + 1 + |x| > n_{\text{nodes}}/2$, $n < 1$, or non-integral $n$.
- **Autodiff at $|x| \ll n$**: automatic derivatives through the contour
  quadrature lose accuracy when $|x| \ll n$ (for example, the third
  $x$-derivative of $J_0$ from `bessel_jn_neighbours(1, x)` at $x = 10^{-6}$
  with 128 nodes gives `-83.2` instead of `3.75e-7`). `HarmonicKernel` avoids
  this by differentiating the Bessel triple analytically through the order
  recurrence.
- These domain guards are not accuracy certificates. Validate quadrature
  resolution and derivatives over the target domain.

### Modified Bessel $K_\nu$ and continuum $F(x), G(x)$ (`syncem.ultrarel`)

- Evaluated by continuous hyperbolic quadratures.
- Public tail-bound helpers bound only the truncated integral tail and exclude
  quadrature and roundoff errors.
- $F(0) = G(0) = 0$ with diverging slopes at $x = 0$, so derivative evaluations
  apply to strictly positive $x$.
