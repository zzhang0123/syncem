# Radiative transfer and ordered slabs

`syncem.transfer`, `syncem.los_moments`, `syncem.kirchhoff`,
`syncem.conversion`, `syncem.magnus`, and `syncem.solutions` are exploratory
modules beyond the main paper's optically thin pure-rotation model. They handle
absorption, Faraday conversion, and ordered line-of-sight radiative transfer.

## Physical CGS moment-driven slab

`moment_driven_slab_cgs` combines local electron-energy moments with
self-absorption and cold-plasma Faraday rotation and conversion in CGS units:

```python
from syncem.los_moments import moment_driven_slab_cgs

# Local electron-number moments M_k = int N(gamma) (gamma - gamma0)^k dgamma.
# This narrow-population illustration does not certify an energy PDF closure.
gamma0, number_density = 2500.0, 1e-12
S = moment_driven_slab_cgs(
    1e8,
    gamma0,
    5e-6,
    number_density,
    0.0,
    number_density * 50.0**2,
    number_density / gamma0,  # illustrative inverse moment approximation
    3.0856775814913673e21,
    n_e=0.03,
    B_par=2e-6,
    phi=0.2,
)
```

### Units, inputs, and assumptions

- **Units**: frequency in Hz, fields in Gauss, path length in cm, and thermal
  or relativistic electron densities in $\text{cm}^{-3}$. Output intensity is
  in $\text{erg}\,\text{s}^{-1}\,\text{cm}^{-2}\,\text{Hz}^{-1}\,\text{sr}^{-1}$.
- **Prefactors and inverse moment**: separate emission and absorption
  prefactors are restored and do not cancel in a physical source function.
  Supply a measured or independently computed inverse moment when precision
  requires it.
- **Boundary terms**: for finite support, pass the three endpoint values
  $[N(\gamma)(\gamma - \gamma_0)^k]_{\text{lo}}^{\text{hi}}$ via
  `boundary_terms`. Zero defaults assert that endpoint jumps vanish or are
  accounted for elsewhere.
- **Approximations in the wrapper**: assumes isotropic ultra-relativistic
  electrons, a second-order local energy-kernel Taylor expansion, and
  $h = \gamma^2$ for absorption (use `kirchhoff.derivative_weighted(...,
  relativistic=True)` for the exact radial $h = \gamma\sqrt{\gamma^2 - 1}$ on
  a NumPy grid). Intrinsic $V$ and $\alpha_V$ are omitted and their error is
  not bounded. Generic `transfer.mueller_matrix` retains all Stokes absorption
  terms.
- **Reduced teaching helper**: `moment_driven_slab` remains a reduced-unit
  demonstration and rejects physical Faraday arguments. Use
  `moment_driven_slab_cgs` for physical slabs.

## Faraday rotation and conversion conventions

- **Rotation**: cold-plasma `mueller_rotation` returns signed Stokes $\rho_V$,
  which is twice the position-angle rotation rate returned by
  `rotation_coefficient`.
- **Conversion**: `mueller_conversion` and `conversion_coefficient` both return
  signed natural $\rho_Q$ with no extra factor of two. Natural conversion mixes
  $U$ and $V$, while sky azimuth $\phi$ rotates $(\rho_Q, \rho_U)$.
- **Cold-plasma limit**: these leading high-frequency cold-dielectric
  coefficients require distribution-dependent replacements in hot or
  non-thermal plasmas.
- **External vs. internal depolarisation**: `rm.burn_depolarisation` is an
  external foreground average, whereas a uniform emitting and rotating slab
  produces $\mathrm{sinc}$ depolarisation at finite Faraday depth.

## Ordered slabs and Magnus expansion

- **Uniform slab**: `transfer_slab` propagates a homogeneous slab via one
  augmented matrix exponential.
- **Nonuniform line of sight**: `transfer_los` chains ordered slabs. Spatial
  discretisation error for varying media must be checked separately.
- **Magnus expansion (`syncem.magnus`)**: order 2 computes the commutator via a
  running prefix in $O(N)$ matrix operations rather than an $O(N^2)$ pair sum.
  It supports unequal slab widths and accepts only order 1 or 2. The commutator
  encodes deterministic spatial ordering, not a statistical cumulant. Ensemble
  transfer also requires source-propagator correlations.

## Technical notes: Padé-13 exponential, scaling, and autodiff

The following details govern extreme-scale evaluations and differentiation in
`transfer_slab` and `transfer_los`:

- **Matrix exponential**: both the 5x5 value exponential and the 8x8 derivative
  exponential use a fixed Padé-13 scaling-and-squaring algorithm with
  $\lceil \log_2(\|A\|_1 / \theta_{13}) \rceil$ squarings and no
  value-dependent control flow across batch elements, enabling reverse-mode
  differentiation through `vmap` and nested `vmap`. Against `mpmath` across 214
  test slabs, the measured relative error is at most
  $4.13\,u\,\max(\|K\,\Delta s\|_1, 1)$ with $u = 2^{-53}$ (a measured
  constant, not a proven bound).
- **Power-of-two source scaling**: rescaling source columns by an exact power
  of two keeps values accurate up to $\max|\varepsilon\,\Delta s| = 1.79 \times
  10^{308}$ and preserves zero-emissivity derivatives. Forward and reverse
  Jacobians of $\Phi S + G \varepsilon$ with respect to $K$ and $\Delta s$ do
  not depend on the scale of $\varepsilon$.
- **High-scale derivative route**: when the binary exponent of the source scale
  (adjusted for small $\Delta s$ and large $\|K\,\Delta s\|$) reaches 896 (or
  always in float32), primal evaluation runs one additional 8x8 exponential,
  roughly doubling primal cost for that call or `vmap` batch. Derivatives that
  overflow float64 become `inf` without raising. Only the primal value is
  checked.
- **Step derivative**: $\partial\,\text{out}/\partial \Delta s = \Phi(\varepsilon - K S)$,
  with its error bound documented in the `transfer_slab` docstring.
- **Failure modes and caching**: `max_squarings=32` sets the static squaring
  budget. Non-finite inputs, $\varepsilon\,\Delta s$ overflow, an exhausted
  squaring budget, or non-finite outputs raise `EquinoxRuntimeError` in eager
  execution and `JaxRuntimeError` inside an outer `jax.jit`. Core routines are
  wrapped with `equinox.filter_jit` and compile once per shape.
