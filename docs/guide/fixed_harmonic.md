# Fixed-harmonic statistical contractions

`syncem.expansion` and `syncem.cumulants` compute local quadratic Taylor and
mixed-moment contractions of fixed-harmonic single-electron Stokes spectra.
For full frequency-channel models with moving line positions, use the top-level
[spectral bases](moment_lattice.md) or [two-regime](two_regime.md) interfaces.

## Quadratic Taylor averages

`build_expansion` precomputes harmonic values, gradients, and Hessians at a
fixed reference $(\gamma_0, \alpha_0, \theta_0)$ and magnetic field `B`,
returning a `QuadraticTaylorExpansion` (alias of `CumulantExpansion`, an
Equinox module):

```python
import equinox as eqx
import jax.numpy as jnp
from syncem.expansion import build_expansion

response = build_expansion([1, 2, 5, 10], 5.0, 0.785, 1.047, B=5e-6)
mean_deviation = jnp.zeros(3)  # offsets in (gamma, alpha, theta)
covariance = jnp.diag(jnp.array([0.01, 1e-4, 0.0]))
stokes = eqx.filter_jit(response)(mean_deviation, covariance)
```

Model arrays are standard Equinox leaves, so callers choose which leaves to
differentiate. Keep runtime array shapes fixed when reusing a compiled
response.

### Validated entry point (`checked_average`)

The direct call `response(mean, covariance)` contracts supplied tensors without
checking validity. Use `checked_average` to validate inputs and carry an
explicit componentwise error envelope:

```python
import jax.numpy as jnp
import syncem

model = syncem.QuadraticTaylorExpansion(
    harmonics=(1,),
    S0=jnp.zeros((1, 3)),
    dS=jnp.zeros((1, 3, 1)),
    ddS=2.0 * jnp.ones((1, 3, 1, 1)),
)
prediction, error = model.checked_average([0.3], [[0.25]], absolute_error=0.0)
# Synthetic quadratic kernel: E[x**2] = 0.3**2 + 0.25 = 0.34.
```

- **Input validation**: checks finite real inputs, shapes, symmetry, and
  positive semidefiniteness in correlation coordinates (so a large independent
  variance cannot hide an invalid block), with tolerance $32 P \epsilon$ and
  no eigenvalue clipping or projection.
- **Error envelope contract**: `absolute_error` is a required caller-supplied
  componentwise envelope in prediction units. The routine validates and returns
  it without deriving a remainder from two moments, certifying physical
  support, or bounding floating-point error. Propagate it through a downstream
  linear map $A$ as $|A|\,\text{envelope}$.

### Moment vs. cumulant contractions

- At the same Taylor degree and with identical statistics, moment and cumulant
  contractions coincide. A Gaussian has zero cumulants above order 2 but
  nonzero fourth and higher moments, which a quadratic kernel average omits.
- The scalar Bell helper in `syncem.cumulants` can construct higher moments by
  zeroing unprovided cumulants. That closure does not guarantee a non-negative
  PDF. Vector contractions support at most four orders and reject higher orders.
- No universal pitch or energy width is safe. Assess the kernel remainder at
  the actual reference, frequency, and precision target.

## Correlated field, energy, and orientation

At a fixed harmonic number, `apply_B` multiplies by the exact $B^2$ factor only
when $B$ is constant or independent of all other variables. For correlated
populations, use `mixed_moments` with `response.mixed_average`:

```python
import jax.numpy as jnp
from syncem import mixed_moments

def average_joint_population(response, offsets, B_over_B0, phi, weights, envelope):
    # response was built at B0 > 0. offsets use the same (gamma, alpha, theta)
    # reference in radians (alpha is the pitch angle, not mu = cos(alpha)).
    W = B_over_B0**2
    field = mixed_moments(offsets, W, weights)
    phase = mixed_moments(offsets, W * jnp.exp(2j * phi), weights)
    return response.mixed_average(field, phase, absolute_error=envelope)
```

- **Inputs**: `offsets` has shape `(samples, P)`, while `B_over_B0`, `phi`, and
  optional relative electron-number weights have shape `(samples,)`. Keep
  samples paired to preserve correlations.
- **Outputs of `mixed_moments`**: `(E[W], E[W * dq], E[W * dq * dq])` with
  shapes `()`, `(P,)`, `(P, P)`. Weights are normalised, while `W` is not.
  A complex zeroth moment may vanish while its higher mixed moments still
  contribute.
- **Outputs of `mixed_average`**: sky `(I, Q, U, V)` and the supplied
  componentwise envelope, both of shape `(harmonics, 4)`. By contrast,
  `response(...)` and `checked_average` return natural `(I, Q, V)`.
- **Exact vs. truncated factors**: $B^2$ and sky rotation $e^{2i\phi}$ remain
  exact while the $q = (\gamma, \alpha, \theta)$ kernel is truncated at degree
  two, retaining mixed terms such as $\mathbb{E}[B^2\,\delta q_i\,\delta q_j]$.
  Moments must be expressed in $\alpha$ rather than $\mu = \cos\alpha$.

### Propagating kernel and moment errors

- For a pointwise kernel remainder $|R_s(q)| \le \rho_s(q)$, use the weighted
  bound $\mathbb{E}[(B/B_0)^2 \rho_s]$. The natural $Q$ bound controls both
  sky $Q$ and sky $U$.
- Componentwise uncertainty $(\epsilon_0, \epsilon_1, \epsilon_2)$ in the three
  moment tensors adds $|S_0|\epsilon_0 + |dS|\epsilon_1 + \tfrac{1}{2}|ddS|:\epsilon_2$.
- `mixed_average` requires an externally justified `absolute_error` and does
  not check joint-moment realisability, physical support, or quadrature error.

## Using fixed-harmonic statistics in spectral fits

In the three-coordinate quadratic builder, each moment block contains 10
distinct monomials (1 constant, 3 linear, 6 symmetric quadratic). Together the
real field block and complex phase block contain 30 real statistical components
before constraints and degeneracies.

Keep three caveats in mind when fitting these statistics:

1. **Realisability**: the 30 numbers are not unrestricted parameters. They must
   be consistent with one non-negative joint distribution on the declared
   support (for example, $|\mathbb{E}[W e^{2i\phi}]| \le \mathbb{E}[W]$).
   `mixed_average` does not verify realisability.
2. **Remainder cannot be inferred from retained moments**: never set unknown
   higher moments silently to Gaussian or independent values to manufacture a
   remainder bound.
3. **Frequency channels need moving lines**: a fixed-frequency channel fit
   requires channel-averaged coefficients with $B$-dependent line positions, a
   single fixed population measure, admissible statistics, and propagated model
   discrepancy. Use [Spectral bases](moment_lattice.md) or
   [`syncem.model`](model.md) for channel-domain inference.
