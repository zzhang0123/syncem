# Single-reference layer (`syncem.model`, v0.7.10)

```{toctree}
:hidden:
:maxdepth: 1

Identifiable SED fits <reconstruction>
Single-reference design <../DESIGN>
Historical acceptance record <../design/model_acceptance>
```

`syncem.model` is the preserved single-reference interface from v0.7.10
(manuscript Section 4). It predicts channel-integrated Stokes spectra from a
finite set of joint population moments (`eq: finite joint response`,
`eq: channel derivative coefficients`) and fits those moments to channel data
(`sec: linear fit`).

> **For new work:** Prefer the top-level 0.8/0.9 interface
> ([Spectral bases](moment_lattice.md) and [Two-regime spectra](two_regime.md)),
> which supports multi-cell lattices, physical electron columns, unit-area
> channels, and two-regime switching. See [the design document](../DESIGN.md)
> for `syncem.model` internals and index layouts.

## Core contracts

- **No silent factorisation**: variables stay joint unless an explicit
  `ParameterMap` assumption is declared.
- **Explicit error budget**: every output carries an `ErrorBudget` whose terms
  are `bound`, `estimate`, `measured`, `unbounded`, or `not_applicable`.
  Missing inputs remain `unbounded`, never zero.
- **Normalisation**: moments are normalised to unit zeroth moment with
  `amplitude` passed separately. Channels default to unit peak response.
- **Reproducible examples**: Examples (a) through (d) below correspond to
  `scripts/model_examples.py` (with continuations in
  `scripts/model_examples_continuum.py` and `scripts/model_examples_fit.py`).
  Run `PYTHONPATH=. python scripts/model_examples.py` to regenerate all quoted
  numbers.

## Example (a): Harmonic smooth-channel benchmark

This benchmark reproduces Section 4.2 (`sec: finite joint response`) of the
manuscript: $\gamma_0 = 20$, $B_0 = 1\ \text{G}$, three bump channels at
$y_j = \nu/\nu_* \in \{2, 4, 8\}$ with 65% support half-widths, the correlated
low-energy population from `tests/model/reference/validation/full_response.py`
(width 1.0, 1,048,576 samples), harmonics through $m = 40$, and truncation
$N = 2$, $L = 8$ (1,306 real moments).

```python
from syncem.model.assumptions import independent_screen
from syncem.model.basis import build_basis
from syncem.model.channels import Channels
from syncem.model.harmonic import HarmonicKernel
from syncem.model.index import Truncation
from syncem.model.moments import JointMoments, Reference, Support
from syncem.model.predict import predict

y = np.array([2.0, 4.0, 8.0])
channels = Channels.bump(centres_hz=y * NU_STAR, widths_hz=0.65 * y * NU_STAR)
reference = Reference(20.0, 1.0, depth_ref=4 * S_DEPTH, scales=(20.0, 1.0, S_DEPTH))
support = Support(gamma=(16, 24), B=(0.8, 1.2), depth=(0, 10 * S_DEPTH), truncated=False)

basis = build_basis(
    HarmonicKernel(m_max=40),
    channels,
    Truncation(8, 8, 2),
    reference,
    support=support,
)
joint = JointMoments.from_samples(samples, basis.index, reference)
screened = JointMoments.from_samples(
    samples,
    basis.index,
    reference,
    parameter_map=independent_screen(basis.index),
    discrepancy="measured",
)
pred = predict(basis, screened, amplitude=1.0)
print(pred.summary())
print(pred.budget.total().kind, pred.budget.unbounded())
```

Key results from `scripts/model_examples.py`:

| Quantity | Value (channels 0, 1, 2) |
| --- | --- |
| `max \|pred - manuscript finite\| / I_direct` (joint moments) | `1.53e-6`, `5.14e-7`, `1.40e-6` |
| `max \|pred - manuscript direct\| / I_direct` (joint moments) | `1.75e-3`, `5.31e-4`, `2.19e-4` (0.175% benchmark) |
| `independent_screen` shift `max \|pred_screen - pred_joint\| / I` | `7.57e-3` (covered by measured term `7.73e-2` of $I$) |
| `numerical` (doubled-node angular convergence check) | `estimate`, max `7.83e-24` |

With no extra inputs declared, `budget.total().kind` is `unbounded` because
`basis_remainder`, `statistical_input`, `physical_kernel`, `depth_model`, and
`amplitude` are unsupplied. Declaring those synthetic inputs and probing
`basis_remainder` via `RemainderInputs.from_samples` turns `budget.total().kind`
into `estimate`, with a conservative envelope of 384 times channel $I$ (the
sum over 81 Legendre pairs with Frobenius norms exceeds the actual $1.75 \times
10^{-3}$ error by five orders of magnitude).

## Example (b): Continuum kernel in the Galactic regime

At $B_0 = 5\ \mu\text{G}$, $\gamma_0 = 3000$, and 0.1 to 3 GHz channels, the
required harmonic order is $m \sim 10^{12}$, so `HarmonicKernel` is refused and
`ContinuumKernel` (`eq: directional continuum`) provides Stokes $I$, $Q$, and
$U$ (with $V$ unmodelled).

```python
from syncem.model.assumptions import isotropic_pitch
from syncem.model.bounds import RemainderInputs
from syncem.model.kernels import ContinuumKernel
from syncem.model.phase import GaussianScreen

centres = np.geomspace(0.1e9, 3.0e9, 8)
channels = Channels.bump(centres_hz=centres, widths_hz=0.3 * centres)
reference = Reference(gamma0=3000.0, B0=5e-6, depth_ref=30.0, scales=(300.0, 5e-7, 5.0))
support = Support(gamma=(2700.0, 3300.0), B=(4.5e-6, 5.5e-6), depth=(0.0, 60.0))
screen = GaussianScreen(mean=30.0, sigma=5.0)

basis = build_basis(
    ContinuumKernel(),
    channels,
    Truncation(0, 2, 2, depth_degree=0),
    reference,
    support=support,
    phase=screen,
)
moments = JointMoments.from_samples(
    samples,
    basis.index,
    reference,
    parameter_map=isotropic_pitch(basis.index),
    discrepancy="measured",
)
remainder = RemainderInputs.from_samples(
    probe,
    basis,
    kernel=ContinuumKernel(),
    phase=screen,
    segment_points=(1.0,),
    angular_residual="probe",
)
pred = predict(
    basis,
    moments,
    amplitude=1e20,
    errors=remainder,
    statistical_input=np.zeros(basis.index.n_real),
)
```

### Reading the continuum budget

- `physical_kernel` remains `unbounded` because the continuum approximation is
  not bounded against the harmonic kernel at $m \sim 10^{12}$.
- Forced basis assumptions (`isotropic_pitch`, `independent_screen`,
  `gaussian_screen`) stay `unbounded` unless the caller supplies an allowance
  via `assumption_allowances` (see Example (d)). Retained $L_\mu = 0$ moments
  cannot test `isotropic_pitch`.
- On the high-frequency exponential tail (above the critical frequency
  $a_B \gamma_0^2 \approx 0.164\ \text{GHz}$), a quadratic single-reference
  Taylor expansion in $z_\gamma$ differs from direct integration by up to 59%
  of $I$. Reducing this error requires narrower $\gamma$ support, higher $N$,
  or multi-cell lattices from the 0.8 layer.

### Anisotropic pitch (`ContinuumKernel(pitch="joint")`)

The default `ContinuumKernel(pitch="isotropic")` assumes uniform pitch. For a
smooth anisotropic pitch law, use `ContinuumKernel(pitch="joint")` with
`Truncation(L_mu, L_eta, N)` and supply joint $(\mu, \eta)$ moments. For direct
averages, pass marginal samples together with `pitch_density=...` to
`direct_channel_average`. Beaming requires $\gamma\sin\theta \gg 1$ and slow
variation of the pitch density over $\sim 1/\gamma$ radians around $\theta$.

## Non-Gaussian independent screens

`syncem.model.screens` provides `LaplaceScreen(mean, sigma)` and
`GammaScreen(mean, sigma, shape=4.0, sign=1)` (matching `fig: screen shapes` in
the manuscript), applied line by line with `depth_degree=0`. At `mean=0`,
`sigma=1`, and $t = \tau\sigma$:

| Screen | Characteristic weight $\Phi(t)$ | Forced assumptions |
| --- | --- | --- |
| `GaussianScreen` | $\exp(-t^2 / 2)$ | `independent_screen`, `gaussian_screen` |
| `LaplaceScreen` | $(1 + t^2 / 2)^{-1}$ | `independent_screen`, `laplace_screen` |
| `GammaScreen` (`shape=4, sign=1`) | $e^{-2 i t}(1 - i t / 2)^{-4}$ | `independent_screen`, `gamma_screen` |

All forced screen assumptions stay `unbounded` in `predict` unless an explicit
allowance is passed through `assumption_allowances`.

## Example (c): Linear fits (`fit_linear`) and identifiability

`fit_linear` fits affine moment models to `StokesData` and pairs with
`identifiability` and `feasibility_checks`:

```python
from syncem.model.fit.diagnostics import feasibility_checks, identifiability
from syncem.model.fit.linear import fit_linear
from syncem.model.fit.observation import StokesData

data = StokesData(
    stokes=stokes,
    noise=sigma.ravel() ** 2,
    mask=jnp.array([True, True, True, False]),  # mask unmodelled V
)
result = fit_linear(basis, data, isotropic_pitch(basis.index))
report = identifiability(basis, data, isotropic_pitch(basis.index))
feasibility = feasibility_checks(result.moments, basis.index, support)
```

- At $N = 0$ (amplitude plus complex $\langle e^{2i\phi}\rangle$), the design
  has full rank (`rank=3`, `null_dim=0`) and passes all computable feasibility
  checks.
- At $N = 1$, the continuum scaling symmetry makes the design rank-deficient by
  3 (`rank=6`, `null_dim=3`). Rank is evaluated on the column-equilibrated
  design $G D$ with $D = \mathrm{diag}(1/\|G_i\|)$ so it is independent of
  `Reference` scales. `covariance` is `None` when rank-deficient, and
  `report.weak(...)` identifies the unconstrained combinations.
- For pre-fit exact reduction and identifiable-combination fits
  (`reduce_response`, `fit_combinations`), see
  [SED fits of identifiable combinations](reconstruction.md).

## Example (d): Caller-supplied assumption allowances

`assumption_allowances={name: ErrorTerm}` in `predict` and
`direct_channel_average` replaces a named assumption's `unbounded` slot with an
allowance in Stokes units. For a correlated two-ray population with an
`EmpiricalScreen`, `screen_factorisation_bound` bounds the omitted covariance
per quadrature node via $\sigma_P \sqrt{1 - |\Phi_R|^2}$:

```python
from syncem.model.bounds import screen_factorisation_bound
from syncem.model.errors import ErrorTerm
from syncem.model.phase import EmpiricalScreen

screen = EmpiricalScreen(jnp.asarray([25.0, 35.0]), jnp.asarray([0.5, 0.5]))
basis = build_basis(
    ContinuumKernel(),
    channels,
    Truncation(0, 2, 2, depth_degree=0),
    reference,
    support=support,
    phase=screen,
)
moments = JointMoments.from_samples(samples, basis.index, reference)
allowances = {
    "independent_screen": screen_factorisation_bound(sigma, phi, amplitude=1e20),
    "isotropic_pitch": ErrorTerm.declared_zero(
        "each ray is uniform in mu by construction",
        shape=(channels.n_ch, 4),
    ),
}
pred = predict(
    basis,
    moments,
    amplitude=1e20,
    statistical_input=0.0,
    amplitude_uncertainty=0.0,
    assumption_allowances=allowances,
)
```

Both assumption slots become `bound` terms labelled `"allowance supplied by
caller"`. `predict` records the allowance without verifying that the caller's
$\sigma_P$ and $\Phi$ hold for the physical source.

## Per-variable caps and symmetry assumptions

### Per-variable degree caps (`max_orders`)

`Truncation(L_mu, L_eta, N, depth_degree=None, *, max_orders=(N_gamma, N_B,
N_depth))` retains only rows with $r \le N_\gamma$, $s \le N_B$, and
$b \le N_{\text{depth}}$ inside the lower set $\Lambda$. `build_basis`
differentiates only in active directions. Its remainder uses the lower-set
margin $S(\Lambda)$ from `syncem.model.lower_set_margin` rather than only the
minimal complement elements.

### Symmetry declarations

`pitch_symmetric(index)` ($\mu \to -\mu$, drops odd $l$) and
`field_reversal_symmetric(index)` ($B \to -B$ locally, drops odd $l + k$ and
zeros finite $V$) declare population symmetries without assuming independence:

```python
from syncem.model import field_reversal_symmetric, pitch_symmetric

both = pitch_symmetric(basis.index).assume(field_reversal_symmetric(basis.index))
moments = JointMoments.from_samples(
    samples, basis.index, reference, parameter_map=both, discrepancy="measured"
)
```

When combined with a factorisation or closure:

- A symmetry acts independently on each factor group.
- A `delta` or `fixed_table` closure with asymmetric entries is accepted, and
  only its even entries enter (representing the symmetrised marginal).
- A `fixed_table` always takes the full unsymmetrised shape and drops symmetric
  entries automatically, recording the dropped entries in `closure_kind`.

## Instrument bandpasses and callable responses

The basis requires smooth responses of compact support above zero frequency.
Represent a tabulated instrument bandpass in overlapping smooth bump references
and propagate the fitting residual as a `response_uncertainty`:

```python
import numpy as np
from syncem.model import Channels, build_basis, combine_basis, fit_bandpass, predict

centres = np.linspace(1.0e9, 2.0e9, 41)
reference = Channels.bump(centres, np.full(41, 0.05e9))
fit = fit_bandpass(reference, nu_table, bandpass_table)  # (n_pts,), (n_ch, n_pts)

reference_basis = build_basis(kernel, reference, truncation, ref, support=support)
basis = combine_basis(reference_basis, fit.channels)  # C_j = sum_k c_jk C_k

prediction = predict(reference_basis, moments, amplitude=N_src, **inputs)
data_error = prediction.propagate(
    fit.operator(), response_uncertainty=fit.response_uncertainty()
)
```

`build_basis(kernel, fit.channels, ...)` builds the same combined basis in one
call. `fit.relative_residual` and `fit.uncovered` report coverage. The
response-error term is an `estimate` and becomes `unbounded` if any residual
falls outside the reference support.

For an analytic formula, use `Channels.from_callable`:

```python
import jax.numpy as jnp

def response(nu):
    t = (nu - 1.4e9) / 0.1e9
    return jnp.exp(1.0 - 1.0 / jnp.maximum(1.0 - t * t, 1e-3))

channel = Channels.from_callable(
    response, (1.3e9, 1.5e9), smoothness=99, derivative_bound={3: D3}
)
```

Derivatives use JAX autodiff. A line-kernel `basis_remainder` is a `bound` only
when `derivative_bound` supplies order $N + 1$ (checked against sampled
derivatives, not verified). The callable is a static field, so closed-over
values cannot be differentiated and each new closure retraces `jax.jit`.

## Memory budgets

`HarmonicKernel(m_max, ..., chunk_budget=2**20, derivatives="analytic")` and
`ContinuumKernel(..., chunk_budget=2**20)` bound working-set memory per
`lax.map` step. Analytic harmonic derivatives avoid nesting `jacfwd` through
the Bessel quadrature (`derivatives="autodiff"` agrees within $10^{-12}$ per
Stokes block). `direct_channel_average` caps samples per step at the kernel's
`samples_per_step`. When nesting an outer `jacfwd`, divide the budget with
`for_tangents`.

## What `syncem.model` does not certify

- **`physical_kernel` and `excluded_tail`**: always caller-supplied inputs.
- **`numerical` budget term**: `|C' - C|` against doubled angular nodes
  contracted with `|m|` is an `estimate`, not a bound. Cross-route comparison
  (`cross_route=True` or `convergence="full"`) is recorded in
  `provenance.finite_checks`, not as a budget term.
- **`basis_remainder` probe**: `RemainderInputs.from_samples` probes envelopes
  at finite points (`estimate`) and requires the predicted population's
  samples. Probing is refused above validated orders ($N > 2$), where
  `predict(samples=...)` leaves `basis_remainder` `unbounded`.
- **`harmonic_truncation` zero bound**: assumes the population lies inside the
  declared `Support`. Concrete samples outside support turn both
  `harmonic_truncation` and a declared-complete `excluded_tail` `unbounded`.
  Without concrete samples the hypothesis remains unchecked.
- **Assumptions and allowances**: a measured assumption term applies only to
  the supplied population. Forced basis assumptions stay `unbounded` unless
  overridden by `assumption_allowances`, which `predict` does not verify.
- **Amplitude slot**: `delta N_src (|C m| + e)`. Missing `amplitude_uncertainty`
  leaves it `unbounded`, `0` declares the amplitude exact, and negative values
  raise.
- **Fit bias and feasibility**: `bias_bound` is `|K| |delta|` for a
  caller-supplied discrepancy (`fit_linear`, or Gauss-Newton linearised
  `estimate` for `fit_bfgs`). It is `unbounded` without a declared discrepancy,
  without `response_uncertainty` when an observing response is applied, or for
  rank-deficient designs. Nodal fits have no bias bound and `unbounded`
  `statistical_input`. Feasibility checks are necessary conditions only.
- **Serialization and fitted hyper-parameters**: fitted maps store `NaN`
  placeholders in the moments pytree (keeping pytree structure independent of
  `theta`) and write fitted values to `theta` and provenance notes. Every
  `to_dict()` serialises non-finite floats as `null` for strict JSON.
