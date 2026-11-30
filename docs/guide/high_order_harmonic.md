# High-order finite-$\gamma$ harmonic channels

At high Lorentz factor and radio frequencies, discrete synchrotron harmonics
reach orders $m \sim 10^{10}$ to $10^{12}$, beyond the JAX contour quadrature
of `HarmonicKernel`. SyncEM provides four specialised entry points depending on
the calculation and error statement needed downstream.

## Choosing an entry point

| Entry point | Calculation | Numerical error statement |
| --- | --- | --- |
| `se.HarmonicShapeBasis.build` | Forward absolute $I, Q, U, V$ for specified physical populations in three intrinsic shape variables | With checking enabled, measures coordinate and finite-cell differences on the population quadrature. |
| `high_order_channel_modes` | One fixed particle and viewing direction with separate $I$, $V$, and line-dependent complex $P$ | Exploratory value. Accelerated harmonic-sum, Bessel, and roundoff errors are `unbounded`. |
| `build_high_order_basis` | Reusable fixed-reference $N \le 1$ moment response matrix (`syncem.model`) | Exploratory coefficients. `kernel_terms.numerical` is `unbounded`. |
| `certify_high_order_basis_coarse` | Optional offline interval enclosure of every stored $N \le 1$ matrix coefficient | Conditional fixed-reference per-column `bound` propagated through `predict`. Raises if a tolerance or resource cap is unmet. |

The base installation includes SciPy for all value routes. Install `mpmath`
before requesting `certify_high_order_basis_coarse`.

## 1. Forward basis in spectral-shape variables (`HarmonicShapeBasis`)

`se.HarmonicShapeBasis` parameterises finite-$\gamma$ line emission by three
intrinsic shape variables: the fundamental frequency spacing, the ratio of
Bessel argument to harmonic order, and a signed polarisation ratio. Each
physical node supplies its absolute line-power scale, sky azimuth, and Faraday
depth.

```python
import syncem as se

channels = se.Channels.at([1.19, 2.6, 4.3], unit="GHz", half_width=0.28)
source = se.Population(
    gamma=3, B="1350 G", mu=0.25, eta=0.65, phi="16 deg", depth=12
)
basis = se.HarmonicShapeBasis.build(channels, spacing=(0.6e9, 2e9))
spectrum = se.predict(source, channels, basis=basis)
```

### Configuration and persistence

- **Inputs**: use finite-width passbands and an inclusive `spacing` interval in
  Hz. `z_edges` sets the Bessel argument-ratio cells, `order` sets the
  amplitude interpolation degree per cell, and `max_orders` caps stored orders
  (including edge padding). A line whose rounded frequency equals a passband
  edge lies outside the open support.
- **Reusable weighted statistics**: call `basis.moments(source)` to save the
  weighted joint statistics (carrying depth values or depth characteristics)
  and replay them on different passbands, ratio cells, or foreground phase
  laws:

```python
stats = basis.moments(source)
stats.save("shape-statistics.npz")
stats = se.HarmonicShapeStatistics.load("shape-statistics.npz")

new_channels = se.Channels.at([1.6, 3.0], unit="GHz", half_width=0.22)
spectrum = se.predict(stats, new_channels, basis=basis)
```

- **Archive support**: `.save` supports point depths, finite depth rules, and
  built-in depth characteristics (`max_atoms` caps the materialised rule size).
  Custom characteristics stay in memory.
- **Error ledger**: `representation` measures finite-cell error against the
  direct transformed integer sum. `coordinate_transform` compares that sum with
  the physical harmonic calculation on the same population quadrature using the
  reference line frequencies. Replay from saved statistics leaves
  `coordinate_transform` `unbounded` because the original geometry is absent.
  Quadrature and floating-point errors remain `unbounded`.

## 2. Fixed-point high-order value route (`high_order_channel_modes`)

`syncem.model.high_order_channel_modes` evaluates the finite-$\gamma$
discrete-harmonic reference at one fixed $(\gamma, B, \mu, \eta)$ point on the
host (separate from JAX `HarmonicKernel`). It preserves natural-basis
$(I, V, Q)$ and applies each line's channel response and Faraday phase before
summing:

```python
from syncem.model import Channels, TaylorPhase, high_order_channel_modes

channels = Channels.bump([1.0e8], [2.0e7])
result = high_order_channel_modes(
    channels,
    gamma=3000.0,
    B=5.0e-6,
    mu=0.0,
    eta=0.0,
    phase=TaylorPhase(0),
    depth_ref=0.1,
)
print(result.modes.I, result.modes.V, result.modes.P)
print(result.routes, result.active_ranges, result.evaluated_orders)
print(result.harmonic_sum.kind, result.quadrature.kind)
```

### Direct sum vs. Euler-Maclaurin acceleration

Each channel's open frequency support and local line spacing $s = \nu_B / D$
determine the candidate integer orders in $(\nu_{j,\mathrm{lo}}/s,
\nu_{j,\mathrm{hi}}/s)$ (padded by two orders for endpoint classification):

- **Direct route** (at most `direct_limit` candidate integers): sums integer
  lines directly, including up to six boundary-padding orders. A narrow
  high-order band can therefore take the direct route.
- **Accelerated route** (denser ranges): evaluates the continuous-order
  integral plus half of each endpoint via the
  [Euler-Maclaurin identity (DLMF 2.10.1)](https://dlmf.nist.gov/2.10.E1) using
  SciPy's real-order `jv`. It does not switch to the continuum $F/G$ kernel.
- **Restrictions on the accelerated route**: restricted to smooth `bump`
  channels with an order span below 16 times the starting order. Dense
  `planck_taper` bands are refused because sharp transitions can be missed.
  Orders beyond $2^{53} - 2$ are refused because float64 cannot resolve unit
  harmonic spacing.

### Reported numerical terms

| Field | Status | Meaning |
| --- | --- | --- |
| `quadrature` | `estimate` (accelerated) or `not_applicable` (direct) | Difference between the last two Gauss-Legendre rules in rows $(I, V, P_b)$. Estimates the integral evaluation only. |
| `harmonic_sum` | `unbounded` (accelerated) or `not_applicable` (direct) | Derivative remainder in DLMF 2.10.1 is not evaluated or bounded. |
| `bessel` | `unbounded` | SciPy special-function evaluation carries no package error certificate at these orders. |
| `floating_point` | `unbounded` | Frequency support, phase, and accumulation roundoff are not bounded. |

A failed quadrature difference check raises `ArithmeticError` by default.
Passing `allow_unconverged=True` returns an exploratory result with
`quadrature_converged=False`. Non-finite response, phase, or accumulated values
and unrepresentable harmonic frequencies always raise `ArithmeticError`.

## 3. Reusable $N \le 1$ basis and optional coarse certificate

### Building an exploratory basis (`build_high_order_basis`)

Prepare a zeroth- or first-order angular moment response matrix once on the
host and reuse it in forward prediction or inference:

```python
from syncem.model import (
    Channels,
    Reference,
    Support,
    Truncation,
    build_high_order_basis,
)

channels = Channels.bump([1.0e8], [2.0e7])
reference = Reference(3000.0, 5.0e-6, depth_ref=0.1, scales=(3000.0, 5.0e-6, 1.0))
support = Support(
    (2000.0, 4000.0), (4.0e-6, 6.0e-6), (-1.0, 1.0), truncated=False
)

basis = build_high_order_basis(
    channels,
    Truncation(0, 0, 0),
    reference,
    support=support,
    n_mu=24,
    n_eta=32,
    atol=1.0e-30,
)
C = basis.response_matrix()
```

For $N = 1$, include moving-line and Faraday-phase derivatives in $(\gamma, B)$
with physical-unit stopping thresholds `atol_gamma` and `atol_B` (scaled by
`reference.scales[0:2]` into dimensionless moment coordinates):

```python
first_order = build_high_order_basis(
    channels,
    Truncation(0, 0, 1, depth_degree=0),
    reference,
    support=support,
    n_mu=24,
    n_eta=32,
    rtol=1e-5,
    atol=1e-30,
    atol_gamma=1e-27,
    atol_B=1e-25,
)
```

Key properties of `build_high_order_basis`:

- **Ridge angular rule**: integrates over viewing angles using
  $\eta = \mu + h_j(\mu)\sinh t$ with a per-channel ridge scale and positive-$\mu$
  parity reconstruction (`angular_rule="tensor"` remains available for low-order
  checks).
- **Stopping thresholds**: `atol`, `atol_gamma`, and `atol_B` stop the inner
  exploratory order integral and do not bound basis coefficients. Failed inner
  checks raise unless `allow_unconverged=True`.
- **Bump support padding**: `Channels.bump` pads stored support outward by one
  float step so exact-binary smooth zeros $c \pm w$ stay inside. The $N = 1$
  route rejects altered channels that clip either zero.
- **Unbounded numerical status**: `kernel_terms.numerical` remains `unbounded`
  unless the optional offline certificate below is attached.

### Optional offline coarse certificate (`certify_high_order_basis_coarse`)

With `mpmath` installed, an offline call can attach a conditional
fixed-reference per-column `bound` to an unchanged $N \le 1$ basis using
unit-peak `bump` channels and `TaylorPhase`:

```python
from syncem.model import certify_high_order_basis_coarse

bounded_basis, report = certify_high_order_basis_coarse(
    basis,
    i00_atol=1e-18,
    max_cells=512,
    max_evaluated_cells=1024,
    max_mode_blocks=900,
)
C = bounded_basis.response_matrix()
E_column = bounded_basis.validated_numerical_term().value
```

How the certificate works and what it excludes:

- **Enclosure method**: certifies the whole angular-domain intensity $I_{00}$
  at the stored binary $(\gamma_0, B_0)$, then encloses every retained entry
  via $|V|, |Q + iU| \le I$ and $|P_l(\mu) P_k(\eta)| \le 1$ (giving
  $(2l+1)(2k+1)I_{00}^{\text{upper}}$, plus depth factors
  $[2(c/\nu_{\text{support,lo}})^2 s_{\text{depth}}]^b / b!$). For $N = 1$, it
  additionally bounds $\gamma/B$ derivative columns via the
  [integer-order Bessel integral (DLMF 10.9.2)](https://dlmf.nist.gov/10.9.E2).
- **Tamper-evident validation**: `bounded_basis` checks its matrix digest,
  numerical envelope, and reference inputs on use. Always read the envelope via
  `validated_numerical_term()` rather than the raw field. Pass `column_atol` to
  fail closed if any column exceeds a target budget.
- **What it does not certify**: the `bound` is conditional on `mpmath`'s
  experimental interval arithmetic and fixed exact-binary inputs. It can be
  orders of magnitude wider than the signal (especially for $N = 1$). It does
  not bound nonzero $(\gamma, B)$ Taylor displacements, omitted physics,
  population tails, downstream floating-point matrix contractions, or final
  inference error.

### Compiled evaluation loop (`jax.jit`)

Compile the moment-to-Stokes contraction once outside the inference loop so
neither basis construction nor certification runs repeatedly:

```python
import jax
import jax.numpy as jnp
from syncem.model import JointMoments, predict

def spectra(moment_vector):
    moments = JointMoments.from_vector(
        bounded_basis.index, moment_vector, bounded_basis.reference
    )
    return predict(bounded_basis, moments, amplitude=1.0).stokes

spectra = jax.jit(spectra)
moment_vector = jnp.zeros(bounded_basis.index.n_real).at[0].set(1.0)
spectra(moment_vector).block_until_ready()
```

## 4. Range pruning in JAX `HarmonicKernel`

In the low-order JAX kernel, `HarmonicKernel` accepts inclusive
`mode_intervals` to exclude inactive orders between separated channels, for
example `HarmonicKernel(100, mode_intervals=((1, 9), (17, 70)))`. Call
`.harmonics()` to inspect the active orders.

- **Automatic intersection in `build_basis`**: intersects `mode_intervals` with
  a conservative union of channel supports over the declared $(\gamma, B)$
  support (padded by one order at each endpoint), recorded as
  `computed_mode_intervals` and `computed_channel_mode_intervals`. Product
  angular routes evaluate per-channel ranges, while tensor and direct routes
  share the union.
- **Truncated ranges**: if manual `mode_intervals` omit a contributing order,
  `build_basis` raises unless `allow_truncated=True`, which marks
  `harmonic_truncation` as `unbounded`.
- **Direct pruning (`for_support`)**: `kernel.for_support(support, channels)`
  returns a support-bound kernel for direct point evaluations. Later calls
  check matching channel edges, ordering, and $(\gamma, B)$ bounds.
  `dataclasses.replace` is rejected on pruned kernels (construct a new kernel
  or use `for_tangents`).
- **Scope**: range pruning reduces Bessel calls in the low-order JAX kernel. It
  does not lower the contour resolution set by `m_max` or enable GHz,
  microgauss high-order `build_basis` calls.

## 5. Technical notes: pilot measurements and internal interval routes

### Pilot measurements (single local configurations)

These local measurements illustrate scale and width for specific test
configurations and are not general speed or accuracy guarantees:

| Test configuration | Route | Measured result and note |
| --- | --- | --- |
| 0.1, 1, 3 GHz, 20% bump, $\gamma = 3000$, $B = 5\,\mu\text{G}$, $\mu = \eta = 0$ | `high_order_channel_modes` (`max_quad_order=2048`) | 2,104 real order samples (vs. $10^{10}$ to $10^{12}$ integer lines). Met `rtol=1e-6` quadrature difference (default `256` failed at 1 and 3 GHz). |
| 100 MHz, 20% bump, $N = 0$, 24 × 32 ridge | `build_high_order_basis` | $C_{I,0} = 1.4167550407 \times 10^{-21}$ in ~1.06 s (128,128 order samples), within 2.6 ppm of independent adaptive $\eta$ quadrature (~7.25 s). |
| 100 MHz, 20% bump, $N = 1$, `depth_degree=0`, 24 × 32 | `build_high_order_basis` | ~1.15 s warm run (138,752 order samples). Inner checks passed. |
| 100 MHz, 10% bump, $N = 0$, 24 × 32 | `certify_high_order_basis_coarse` (`i00_atol=1e-18`) | Median ~0.99 s (385 angular cells, 119 blocks). Fast $I_{00} = 7.09 \times 10^{-22}$ vs. bound $9.99 \times 10^{-19}$ (too wide for relative science accuracy). |
| 100 MHz, 20% bump, $N = 1$, 8 × 12 | `certify_high_order_basis_coarse` (`i00_atol=2e-18`) | ~1.57 s. Finite derivative-column bound $\sim 9.0 \times 10^{35}$ (valid coarse enclosure, not usable for tight science tolerances). |
| Compiled 1-channel, 3-column prediction | `jax.jit(spectra)` | Median 4.58 $\mu$s vs. 2.40 ms eager `predict` (3.90 $\mu$s raw matrix product). |
| 0.1 GHz, 20% bump, fixed point | Internal dense interval route (`atol=1e-19`) | ~0.33 s without phase (117 blocks) and ~0.56 s with `TaylorPhase(0)` (194 blocks), vs. ~0.6 ms exploratory. |

### Internal interval-arithmetic routes

- **Bessel and Airy enclosures**: public high-order values use SciPy's `jv`
  (citations to [DLMF 10.20.4](https://dlmf.nist.gov/10.20.E4) and
  [10.20.7](https://dlmf.nist.gov/10.20.E7) note a future uniform asymptotic
  route, not a bound on SciPy). Internal fixed-point sparse and dense interval
  routes combine [DLMF 10.9.2](https://dlmf.nist.gov/10.9.E2) and the
  [Airy integral (DLMF 9.5.1)](https://dlmf.nist.gov/9.5.E1) with monotonic
  bump hulls and block bisection over integer intervals until a requested
  absolute tolerance is met or a resource cap raises.
- **Near-axis geometry**: fixed-point geometry evaluates the Doppler
  denominator and $\eta - \beta\mu$ using cancellation-resistant identities so
  rounding $\beta \to 1$ does not erase nonzero Stokes $V$. These
  rearrangements do not constitute a floating-point error envelope.
