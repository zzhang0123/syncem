# Faraday rotation and screens

SyncEM provides three levels of Faraday-rotation modelling depending on whether
rotation is an external foreground screen, a conditional screen attached to a
population, or internally mixed emission and rotation.

| Use case | Entry point | Scope |
| --- | --- | --- |
| External or conditional screen in a spectral basis (0.8 / 0.9) | `se.GaussianScreen`, `se.LaplaceScreen`, `se.GammaScreen`, `se.CumulantScreen`, `se.Conditional` | Enters channel average at emission frequency |
| Discrete external foreground screen | `syncem.rm.screen_polarisation`, `burn_depolarisation`, `rm_moments` | Pure rotation of incident $P_0 = Q + iU$, no absorption |
| Internally mixed emission and pure rotation | `syncem.faraday.emission_polarisation`, `joint_faraday_moments`, `joint_faraday_average` | Correlated per-emitter spectra and Faraday depth |

Absorption and Faraday conversion require the separate
[radiative transfer](transfer.md) interfaces.

## 1. Screens in 0.8 and 0.9 populations

Declare `depth` on a `se.Population` to attach an independent screen, or wrap
it in `se.Conditional(...)` when the screen parameters depend on emitting
coordinates:

```python
import jax.numpy as jnp
import syncem as se

def screen(gamma):
    mean = 8.0 + 0.1 * jnp.log(gamma.value / 1e4)
    return se.GaussianScreen(mean, 0.5)

source = se.paper.population("E2").replace(depth=se.Conditional(screen))
```

A conditional characteristic screen multiplies complex linear polarisation at
the parent point and emission frequency. Independent foreground factors
multiply it there. Putting `depth` on a lattice axis or conditioning another
law on `depth` requires a depth distribution with quadrature nodes. See the
[two-regime guide](two_regime.md) for conditional screens across harmonic and
continuum branches.

### Finite-band cumulant screens (`CumulantScreen`)

`se.CumulantScreen([k1, k2, k3, k4], tau_max=...)` evaluates a finite-order
exponential of depth cumulants in the phase variable $\tau = 2(c/\nu)^2$:

- Supply a finite `tau_max` in $\text{m}^2$ whenever the third or fourth
  cumulant is nonzero.
- Evaluations outside $[-\tau_{\max}, \tau_{\max}]$ and parameter intervals
  that permit unphysical amplification ($|\Phi(\tau)| > 1$) are rejected.
- Passing the magnitude check does not bound the error from omitted higher
  cumulants. Compare against an explicit depth law (`GaussianScreen`,
  `LaplaceScreen`, or `GammaScreen`) when a physical reference is available.

## 2. Discrete external screens (`syncem.rm`)

`rm_moments` is the descriptive alias for `gaussian_rm_cumulants`. Neither name
establishes Gaussianity. Use `burn_depolarisation` for a declared Gaussian
screen, or `screen_polarisation` for a discrete weighted screen without a
Gaussian closure:

```python
import jax.numpy as jnp
from syncem.rm import screen_polarisation, rm_moments

mean_rm, var_rm = rm_moments([-1.0, 1.0])
P = screen_polarisation([1.0, -1.0], [-1.0, 1.0], jnp.sqrt(jnp.pi / 4))
# P is -1j: incident polarisation and RM are correlated across the two rays.
```

### Input contract and perturbation bound

- **Units**: RM in $\text{rad/m}^2$ and wavelength $\lambda$ in metres.
- **Shapes**: incident `P0 = Q + iU` is a scalar or a 1D vector matching the RM
  samples. Wavelengths have any shape, which becomes the output shape. Optional
  weights are non-negative relative masses.
- **Perturbation bound (fixed normalised weights)**:
  $$
  |\delta P| \le \sum_i w_i |\delta P_{0,i}| + 2\lambda^2 \sum_i w_i |P_{0,i}| |\delta \mathrm{RM}_i|
  $$
  Weight changes add $\max(|P_0|) \sum_i |\delta w_i|$ using consistent
  intermediate values. Sampling and quadrature errors remain external inputs.

## 3. Mixed emission and Faraday rotation (`syncem.faraday`)

Under pure rotation with no incident background, absorption, scattering, or
conversion, the observed complex polarisation is:

$$
P(\nu) = N_{\mathrm{src}}\, \mathbb{E}\!\left[K_P(\nu, p)\, e^{2 i \lambda^2 \phi_{\mathrm{depth}}}\right]
$$

where the positive measure counts source electrons, depth is in
$\text{rad/m}^2$, $\lambda$ is in metres, and $K_P = Q + iU$ is in the sky
basis. Depth, energy, field, and orientation may be arbitrarily correlated, and
each emitter may have its own spectral shape.

### Direct discrete average and path preprocessing

- `emission_polarisation(emission, depths, lam, weights=None, source_column=1.0)`
  evaluates the discrete average. `depths` has shape `(n,)`. `emission` is a
  scalar, `(n,)`, or `(n, *lam.shape)`. Relative weights are normalised
  internally while `source_column` is a separate non-negative scalar. Complex
  emissivity is never normalised as a probability weight.
- `syncem.rm.faraday_depth_practical(n_e_cm3, B_par_uG, s_pc)` integrates from
  **each node to the observer (last node)** using trapezoids and the rounded
  `0.812` coefficient. Positions increase toward the observer and field
  reversals are allowed. Add any exterior foreground depth to all nodes. This
  NumPy helper is not differentiable, whereas gradients with respect to depths
  in `emission_polarisation` are supported.

### Finite joint Faraday moment contraction

Represent the intrinsic per-source kernel as $\sum_a c_a(\lambda)\psi_a(p) + r$.
`joint_faraday_moments` collects $M_{ab} = \mathbb{E}[\psi_a (\text{depth} -
\text{depth}_{\text{ref}})^b]$ for $b = 0 \dots L$ and the absolute remainder
term $A_a = \mathbb{E}[|\psi_a|\, |\text{depth} - \text{depth}_{\text{ref}}|^{L+1}]$.
`joint_faraday_average` contracts those moments with `c`:

```python
import jax.numpy as jnp
from syncem.faraday import (
    emission_polarisation,
    joint_faraday_moments,
    joint_faraday_average,
)

lam = jnp.linspace(0.0, 0.8, 9)
x = jnp.array([-0.8, 0.2, 1.0])
depth = jnp.array([-0.4, 0.1, 0.6])
weights = jnp.array([1.0, 2.0, 4.0])

psi = jnp.stack([jnp.ones_like(x), x, jnp.exp(2j * x)], axis=-1)
c = jnp.stack([1 + lam, 0.3j * lam, -0.2 + lam**2], axis=-1)
emission = psi @ c.T

reference = emission_polarisation(emission, depth, lam, weights, source_column=5.0)
M, absolute_next = joint_faraday_moments(
    psi, depth, 8, weights, reference_depth=0.1
)
prediction, envelope = joint_faraday_average(
    c, M, lam, reference_depth=0.1, source_column=5.0,
    absolute_next=absolute_next, source_error=0.0,
)
assert jnp.all(jnp.abs(prediction - reference) <= envelope + 1e-13)
```

Contraction formulas with $t = 2\lambda^2$:

$$
\text{prediction} = N_{\mathrm{src}}\, e^{i t \phi_{\mathrm{ref}}} \sum_{a,b} c_a \frac{(i t)^b}{b!} M_{ab},
\qquad
\text{error} = N_{\mathrm{src}}\!\left(\text{source\_error} + \frac{|t|^{L+1}}{(L+1)!} \sum_a |c_a| A_a\right)
$$

### Contracts and caveats for mixed rotation

- `source_error` (bounding $\mathbb{E}|r|$ per source) and `absolute_next` are
  mandatory inputs. For continuous populations they require independent support,
  derivative, or distributional justification. Retained moments do not determine
  them.
- For a finite frequency channel, integrate the **combined** emitted and
  rotated spectrum and propagate the envelope with absolute observing weights.
  Rotating an already channel-integrated spectrum generally yields a different
  answer.
- Real-space source-depth pairing determines pure-rotation observables but does
  not imply a unique 3D spatial geometry.
- Perturbation bound at fixed measure and column:
  $|\delta P| \le N_{\mathrm{src}}(\mathbb{E}|\delta K_P| + 2\lambda^2 \mathbb{E}[|K_P|\,|\delta \text{depth}|])$.

## Numerical and autodiff notes (`screen_polarisation`)

The following implementation details apply when differentiating or running
`syncem.rm.screen_polarisation` at extreme scales:

- **Memory**: forward evaluation scans rays to avoid allocating a
  `(n_rays, *lam.shape)` phase array. Reverse-mode autodiff can still retain
  per-ray intermediates.
- **Weight normalisation**: relative weights are scaled by an exact power of
  two in float64 (supporting float16, bfloat16, and float32 inputs). Largest
  weights from $2^{-1022}$ ($\approx 2.2 \times 10^{-308}$) to $1.79 \times
  10^{308}$ evaluate `w / max(w)`. A subnormal largest weight raises an error.
  On XLA CPU, weights below $2^{-1022} \max(w)$ flush to zero, dropping at most
  $n \cdot 2^{-1022}$ of total mass.
- **Second derivatives in weights**:
  - Hessians in log-weights ($w = e^\theta$) are exact in all autodiff modes
    down to $\max(w) \approx 10^{-307}$.
  - For $\max(w) \ge 2^{-958}$, Hessians in $w$ are exact where representable
    and signed `inf` otherwise, except `jacfwd` over `jacfwd` returns `NaN` or
    `inf` once $\sum w < 2^{-512}$.
  - For $\max(w) < 2^{-958}$, exact Hessians in $w$ overflow float64 (`NaN`, or
    wrong-sign `inf` under `jacrev` over `jacrev`). Rescaling $w \to \lambda w$
    recovers the exact Hessian via $H(w) = \lambda^2 H(\lambda w)$.
- **Large phases**: finite phase values alone do not guarantee accurate
  trigonometric argument reduction at arbitrarily large $2\lambda^2 \mathrm{RM}$.
  Validate floating-point accuracy separately in high-RM regimes.
