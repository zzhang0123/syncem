# `syncem.model`: finite joint response and spectral fits

This document describes the single-reference `syncem.model` interface.
For the 0.8 and 0.9 layers, see the [architecture overview](design/architecture.md).
The sections below explain how a finite set of joint population moments
predicts channel-integrated Stokes spectra with an
explicit error budget, how assumptions about the population are declared, and
how the same response matrix serves prediction and fitting. It follows the
manuscript (Zhang, Chluba & Watson, *A statistical framework for the modelling of
synchrotron emission*), whose equation labels are quoted in backticks;
anything the manuscript does not define is tagged `[extension]`.

Section 12 records the test inventory of the 0.2.0 acceptance run on
2026-09-24, after three rounds of review fixes (test files, what each
establishes), and the numbers the executed README examples printed.
Section 12.10 records the changes of 0.3.0, released 2026-09-25 (task T-004:
dependency robustness, bounded memory, recurrence-based derivatives,
per-variable caps, symmetry assumptions, and the derivative rules of the
transfer and weight-normalisation code) and their acceptance in two
environments. Sections 10.1, 12.11 and 12.12 record the changes of 0.4.0
(task T-006: response reduction, fits of identifiable combinations and the
`[extension]` continuum SED example, a smooth correlated population in 72
channels over 0.4-3 GHz from the 2026-09-26 manuscript draft; task T-007: the
transfer value, `d out / d ds` and third-derivative tests). The pass/fail
record of the suite is kept outside this document.

## 1. Principles

1. `SpectralBasis` is the one expensive object (kernel, channels, truncation,
   reference point and phase route). Everything downstream is linear algebra
   on the real moment vector `m`. `predict` and `fit` share one response
   matrix `C`.
2. Assumptions are parametrisations of `m` (`ParameterMap: theta -> m`),
   never switches inside the physics. No independence, isotropy or
   Gaussianity is a default; each is an opt-in object and is recorded in
   every output.
3. Dirac-line kernels are evaluated only after pairing with a smooth,
   compactly supported channel response. The Faraday phase and any screen
   characteristic function multiply each harmonic line at its own
   `tau_m = 2 lambda_m^2` inside the channel sum (`eq: channel kernel`;
   screen routes `eq: channel screen response`).
4. Every approximation carries an `ErrorTerm(value, kind, note)` with
   `kind in {bound, estimate, measured, unbounded, not_applicable}`. A missing
   input is `unbounded` (`value=None`), never zero. `ErrorBudget.total()` is
   `unbounded` when any term is, otherwise the sum with the weakest kind.
5. Every object names in `LABEL` the main.tex label it implements, or
   `[extension]` with a one-clause description.
6. Coordinates are the manuscript's Legendre cosines `(mu, eta)` and the
   dimensionless displacements
   `z = ((gamma - gamma0)/s_gamma, (B - B0)/s_B, (varphi - varphi_ref)/s_varphi)`
   (the offsets of `eq: channel basis expansion` divided by fixed positive
   scales, `[extension]`). Moments and bases are stored in `z`;
   the raw-displacement form of `eq: explicit joint moments` is
   `M_raw = s_gamma^r s_B^s s_varphi^b M_z`. The manuscript's worked example
   uses `scales = (gamma0, B0, 1/(2 (c/nu_*)^2))`.

Units: Gauss, Hz, rad/m^2, metres for wavelengths, erg/s/sr per electron for
harmonic powers; channel outputs are channel-integrated powers for
`unit_peak` channels and per-Hz averages for `unit_integral` channels.
Importing `syncem` enables float64.

## 2. Object model

```
syncem/model/
  index.py         Truncation, MomentIndex, Entry, lower_set_margin
  errors.py        ErrorTerm, ErrorBudget, AssumptionRecord, Provenance
  channels.py      Channels (from_basis, from_callable)
  bandpass.py      fit_bandpass, BandpassFit
  phase.py         TaylorPhase, GaussianScreen, CumulantScreen, EmpiricalScreen
  screens.py       LaplaceScreen, GammaScreen (fig: screen shapes)
  moments.py       Reference, Support, PopulationSamples, JointMoments
  bounds.py        RemainderInputs, screen_/azimuth_factorisation_bound, depth_error_bound
  assumptions.py   Factorisation, Closure, ParameterMap, named constructors
  kernels.py       KernelModel protocol, Modes, ContinuumKernel, PolynomialTestKernel, required_m_max
  harmonic.py      HarmonicKernel
  basis.py         build_basis, SpectralBasis, basis_convergence, combine_basis
  predict.py       predict, direct_channel_average, Prediction
  adapters.py      to_joint_faraday, fixed_harmonic_comparison, burn_screen_check
  fit/observation.py  StokesData
  fit/linear.py       fit_linear, fisher
  fit/nonlinear.py    Transform, LogDensity, fit_bfgs, fit_nodal
  fit/diagnostics.py  identifiability, feasibility_checks
  fit/result.py       FitResult
```

Files whose name starts with an underscore are private helpers of the module
they sit next to; their public names are re-exported from the public module.
All classes are immutable `equinox.Module`s. Shape and configuration errors
raise `ValueError` at trace time; value errors (non-finite, negative, out of
range) raise through `equinox.error_if`, so they work under `jax.jit`. Every
traced path supports JIT and automatic differentiation. `scipy` is used only
in the tests.

The data flow is

```
Channels + kernel + Truncation + Reference + phase route
        --build_basis-->  SpectralBasis (I_basis, V_basis, P_basis, kernel_terms)
PopulationSamples | ParameterMap(theta)  -->  JointMoments (m0, m2)
SpectralBasis + JointMoments + amplitude  --predict-->  Prediction (stokes, budget, provenance)
SpectralBasis + StokesData + ParameterMap --fit_linear / fit_bfgs / fit_nodal-->  FitResult
```

## 3. Index layout (`index.py`)

`Truncation(L_mu, L_eta, N, depth_degree=None, *, max_orders=None)` holds
static integers. `N` is the total Taylor degree. `depth_degree=None` uses the
main-text cutoff `r + s + b <= N` for the `P` block; `depth_degree=L` uses the
`[extension]` depth-degree layout `r + s <= N, b <= L`.
`max_orders=(N_gamma, N_B, N_depth)` `[extension]` (each an int or `None`)
also requires `r <= N_gamma`, `s <= N_B`, `b <= N_depth` (Section 3.1).

Rows are tuples `(l, k, r, s, b)` in lexicographic order:

| block | rows | size |
|---|---|---|
| `h0` | `l <= L_mu`, `k <= L_eta`, `r + s <= N`, `b = 0` | `n0 = (L_mu+1)(L_eta+1) C(N+2, 2)` |
| `h2` | `l + k` even (with `parity=True`), `r + s + b <= N` | `n2 = n_+ C(N+3, 3)` (`[extension]` depth-degree layout: `n_+ C(N+2, 2)(L+1)`) |
| `h0_ext` | real rows with `l + k` even, `b >= 1`, same cutoff as `h2` | not part of `m` |

Here `n_+ = [(L_mu+1)(L_eta+1) + d]/2` with `d = 1` iff both limits are
even. Slot 0 is `M0_{00;000} = 1`. `h0_ext` is used by `ParameterMap`
(azimuth separability needs `M0` with `b > 0`) and by
`JointMoments.from_samples`. `parity=True` (default) drops the `h2` rows with
`l + k` odd because their bases vanish identically (`eq: angular parity`);
`parity=False` keeps them `[extension]`. `components` without `"V"` drops the
odd-parity `h0` rows (continuum kernel).

Flattening (`eq: linear basis`):
`m = concat(M0[h0], Re M2[h2], Im M2[h2])`, `n_real = n0 + 2 n2`. `I` bases
are nonzero only on `h0` rows with `l + k` even, `V` bases only on `l + k`
odd (masks `parity_I`, `parity_V`); both parity classes stay in `h0` because
they are different moments.

Worked enumeration at `(L_mu, L_eta, N) = (2, 2, 2)`: `n0 = 9 * 6 = 54`,
`n_+ = 5`, `n2 = 50`, `n_real = 154`, free parameters 153.

| block | slot formula | index tables |
|---|---|---|
| `h0` | `6 (3 l + k) + i(r, s)` | `i: (0,0)->0, (0,1)->1, (0,2)->2, (1,0)->3, (1,1)->4, (2,0)->5` |
| `h2` real | `54 + 10 p(l, k) + j(r, s, b)` | `p: (0,0)->0, (0,2)->1, (1,1)->2, (2,0)->3, (2,2)->4`; `j` over `(0,0,0), (0,0,1), (0,0,2), (0,1,0), (0,1,1), (0,2,0), (1,0,0), (1,0,1), (1,1,0), (2,0,0)` |
| `h2` imaginary | real slot + 50 | |

Checks: slot of `M0[l=1,k=2;r=1,s=0]` is 33; `Re M2[l=0,k=2;r=0,s=1,b=0]`
is 67 and its imaginary part 117; `h0_ext` has 20 rows. Other sizes
(`n0 / n2 / n_real`): `(1,1,1) -> 12/8/28`; `(0,0,2) -> 6/10/26`;
`(2,2,N=2,depth_degree=3) -> 54/120/294`. `MomentIndex.labels()` prints
`"M0[l=1,k=2;r=1,s=0]"` and `"Im M2[l=0,k=2;r=0,s=1,b=1]"`. Tables are
tuples, so an index is hashable and can be a static field.

### 3.1 Per-variable caps `[extension]`

The caps intersect the cutoffs above with `r <= N_gamma`, `s <= N_B`,
`b <= N_depth`. Caps that remove no row normalise to `None`, so a
non-binding `max_orders` gives a `Truncation` equal to (and hashing like) the
default and a byte-identical `MomentIndex`; `is_capped()` is true only when a
row is removed. In the `[extension]` depth-degree layout
`N_depth < depth_degree` raises `ValueError` (set `depth_degree` instead),
because the adapters enumerate `b` up to `depth_degree`. `caps()` returns
the effective limits, `max_b()` honours `N_depth`, so `build_basis` picks
`TaylorPhase(min(N, N_depth))`. `main_text_sizes` has no closed form for a
capped truncation and raises. Sizes (`n0 / n2 / n_real`):

| truncation | sizes |
|---|---|
| `(2, 2, 2)` | 54 / 50 / 154 |
| `(2, 2, 2, max_orders=(None, 0, None))` | 27 / 30 / 87 |
| `(2, 2, 2, max_orders=(1, 1, None))` | 36 / 40 / 116 |
| `(2, 2, 2, max_orders=(None, None, 0))` | 54 / 30 / 114 |
| `(8, 8, 2)` | 486 / 410 / 1306 |
| `(8, 8, 2, max_orders=(None, 1, None))` | 405 / 369 / 1143 |
| `(8, 8, 2, max_orders=(None, 0, None))` | 243 / 246 / 735 |

The retained `(r, s, b)` set is a lower (downward-closed) set `Lambda`.
`margin_rows()` returns its telescoped margin `S(Lambda)`
(`lower_set_margin`, Section 8.1): for the main-text layout the margin of
the `P` row set (the `I, V` set is its `b = 0` section), for the
`[extension]` depth-degree layout the margin of the `(r, s)` set with `b = 0`
(the depth order is bounded by the depth tail). The basis cost falls with
the caps: `_basis_taylor.needed_orders` collects the `(r, s)` of the
retained rows and `angular_taylor(..., orders=)` chooses, for each nested
forward level, the direction set (`z_gamma`, `z_B` or both) with the fewest
forward tangents (`_harmonic_taylor.level_plan`; at `N = 2`, 9 tangents
uncapped, 6 with `N_B = 1`, 4 with `N_B = 0`). An uncapped truncation takes
the same all-direction plan as before.

The provenance `truncation` record and `JointMoments.to_dict()["index"]`
carry `max_orders` after `depth_degree`: `null` when uncapped, otherwise the
binding `[N_gamma, N_B, N_depth]` with `null` for an uncapped variable.

Rows of the response matrix `C` (`(4 n_ch, n_real)`, channel-major, Stokes
order I, Q, U, V): `C[I_j, h0] = I~_j` masked by `parity_I`;
`C[V_j, h0] = V~_j` masked by `parity_V`; with `P~ = a + i b`:
`C[Q_j, Re] = a`, `C[Q_j, Im] = -b`, `C[U_j, Re] = b`, `C[U_j, Im] = a`.
All other entries are zero.

## 4. Channels (`channels.py`)

`Channels` holds `family`, `centres_hz`, `widths_hz`, `support (n_ch, 2)`,
Gauss-Legendre `nodes`/`weights` on each support (for the continuum route),
`normalisation`, `smoothness` and family parameters. `__call__(nu_hz)`
returns the differentiable response `(n_ch, *nu.shape)`, exactly zero at and
outside the support edges.

| family | response | smoothness |
|---|---|---|
| `bump` (default; the `k = 1` shape of `eq: forward response families`) | `exp[1 - 1/(1 - t^2)]`, `t = (nu - c)/w` | C-infinity (99) |
| `planck_taper(taper)` | flat centre, Planck tapers | C-infinity |
| `raised_cosine` | | 1 |
| `tophat` | | 0 |
| `gaussian(support_sigma=6)` | truncated at `support_sigma` sigma; edge jump recorded | 0 |
| `from_table(..., smoothness=, argument="nu"\|"omega")` | interpolated table | declared |
| `from_basis(reference, coefficients)` | `sum_k c_jk phi_k` in another `Channels` | the reference's |
| `from_callable(fn, support, smoothness, derivative_bound=None)` | a JAX-differentiable `fn(nu)` | declared |

`normalisation="unit_peak"` (default) gives band-integrated powers (the
acceptance benchmark's normalisation; main.tex uses unit area);
`"unit_integral"` gives `int R(nu) dnu = 1` per Hz.
`build_basis` requires `smoothness >= N + 1` for a `basis_remainder` of kind
`bound`; otherwise that term is `unbounded` with the reason. No `2 pi`
factor enters anywhere; `from_table(..., argument="omega")` converts
`R_nu(nu) = R_omega(2 pi nu)`. `width_ratio()` is recorded in
`provenance.numerics`; `edge_jump()` returns the largest unit-peak response
at a support edge (0 for continuous families).

Composed responses. `from_basis(reference, coefficients)` takes
`coefficients (n_ch, n_ref)`, real, finite and concrete, each row with a
nonzero entry. A reference that is itself a basis is flattened. Row `j` is
exactly zero outside the hull of the supports of the references with
`c_jk != 0`. The support, `nodes` and `weights` follow that nonzero pattern
at construction, so a coefficient array replaced later must keep it. The
channel kernel and its Taylor coefficients are linear in `R_j`, so
`build_basis` builds the reference basis (with its convergence
estimate and route check) and `combine_basis(reference_basis, channels,
*, E_phys=None)` returns `C_j = sum_k c_jk C_k`. Each kernel term becomes
`|c| @` the reference term and keeps its kind. `E_phys` then refers to the
instrument channels. No radiation integral of the combined responses is
evaluated. `combine_basis` requires `channels.reference_channels` to equal
`reference_basis.channels` under `equinox.tree_equal` (callables compared
by identity, tables by value), because `describe()` names a callable only
by `__qualname__` and a table only by its length. Integrating one combined
response directly over its hull is less accurate at the same node counts:
the product route places one cell across the flat zeros of the inner
references. Both product-route methods converge to the same columns
(`test_channel_compose_extremes.py`, `slow`). Against `combine_basis` at
128 outer/inner nodes, the largest Stokes-block discrepancy is:

| case | method | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| `w/c = 0.3`, `N = 2` | direct hull cell | 0.36 | 2.3e-2 | 4.6e-3 | 9.3e-5 |
| `w/c = 0.3`, `N = 2` | `combine_basis` | 1.4e-2 | 2.8e-4 | 4.6e-7 | 0 |
| `w/c = 1e-3`, `N = 1` | direct hull cell | 0.13 | 5.9e-3 | 4.7e-5 | 3.5e-6 |
| `w/c = 1e-3`, `N = 1` | `combine_basis` | 4.9e-3 | 3.0e-4 | 2.0e-7 | 0 |

On the tensor route the angular nodes do not depend on the channel support,
and the two methods agree to rounding (`1e-12`) for any combination.
`basis_convergence` of a combined basis rebuilds it on the hull rule, so on
the product route it describes that rule rather than the combined columns.
The `numerical` term that `build_basis` returns is `|c| @` the reference
estimate.

`from_callable(fn, support, smoothness, derivative_bound=None, *,
normalisation="unit_peak", n_nu=64)` takes one callable or one per channel,
elementwise from Hz to the response, and a support `(2,)` or `(n_ch, 2)`
with `0 < nu_lo < nu_hi` finite, stored exactly. `__call__` evaluates `fn`
inside the open support and returns exactly zero outside it. Derivatives
`R^(r)` come from JAX autodiff of `fn`. The eager checks can refute the
declarations, and passing them does not verify them. They require finite real
values of the input's shape on the nodes and 2048 interior points, a JAX
trace of `fn'`, and, when `smoothness >= 1`, vanishing `R^(k)` one
floating-point step inside each edge for `k = 0 .. min(smoothness, 4)`
(`|R^(k)| w^k` at most `1e-6` of the sampled peak, `w` the half-width). The
extension by zero of a `C^k` response has these derivatives zero. Every declared bound
must be at least the sampled `|R^(r)|`. `derivative_bound` is
`{order: sup|R^(order)|}` (scalar or `(n_ch,)`, Hz^-order times the
response units). Its value decides the kind only and enters no computed
envelope, so supplied `RemainderInputs` must be derived from it. On a line
kernel, `basis_remainder` is a `bound` only when the order `N + 1` is
declared (`derivative_bound_reason(N + 1) is None`). Otherwise it is an
`estimate`, also from supplied `RemainderInputs`, and its note says why.
Both composed families use the response as supplied: `normalisation` names
its units and `peak_scale()` is one. Known limitation: `response_fn` is a
static field. Parameters closed over by `fn` are constants, so a basis
cannot be differentiated in them, and each new closure is a new static
value that `jax.jit` retraces and recompiles.

`bandpass.fit_bandpass(reference, nu_hz, response, *, argument="nu",
oversample=8)` fits a measured table by least squares on its samples. The
measured response is the linear interpolant of the table, zero outside its
grid. The residual `Delta R_j` is evaluated on a check grid: the table grid
with `oversample` points per interval, plus `4 n_nu` Gauss-Legendre nodes
on every reference support. With nonnegative references and
`Phi = sum_k phi_k`, `d_jk = max |Delta R_j| / Phi` over the check points
where `phi_k > 0` covers `|Delta R_j| <= sum_k d_jk phi_k` there. Since
`|Q_m|, |U_m|, |V_m| <= I_m` line by line, the response error of every
Stokes datum of channel `j` is at most `sum_k d_jk I_k`
(`eq: chromatic beam response`). `BandpassFit.response_uncertainty()` puts
`d_jk` on the `I` column of reference `k`, `(4 n_ch, 4 n_ref)`, kind
`estimate`. It is `unbounded` when a residual lies where no reference
reaches (`uncovered > 0`): the reference set must cover the measured
support, including the last interpolation interval. It is also `unbounded`
when a table row does not start and end at zero (`open_edges`), since the
response beyond the grid is then not given. Least-squares coefficients
below `1e-13` of the row's largest are set to zero before the support is
fixed, and the residual is computed afterwards. A large `d_jk` on an outer
reference means that only its tail covers the residual near the edge of the
reference set: the covering is valid but loose. `operator()` is
`c (x) 1_4`, so `predict(reference_basis, ...).propagate(fit.operator(),
response_uncertainty=fit.response_uncertainty())` bounds the instrument
data with the response error included. `propagate` multiplies `delta R`
by `|stokes| + envelope`, which covers the error of the predicted `I_k`.

## 5. Phase routes (`phase.py`)

A `PhaseWeights` object returns `(n_weights, *tau.shape)` complex weights at
`tau = 2 lambda^2`, `lambda = C_SI_M / nu` in metres, evaluated per harmonic
line or per frequency node.

| route | weights | forced assumptions |
|---|---|---|
| `TaylorPhase(degree)` (default) | `w_b = exp(i tau varphi_ref) (i tau s_varphi)^b / b!`, `b = 0..degree` | none |
| `GaussianScreen(mean, sigma)` | `w_0 = exp(i tau mean - tau^2 sigma^2 / 2)` (`eq: independent gaussian screen`, Burn) | `independent_screen`, `gaussian_screen` |
| `CumulantScreen(kappa (4,), g5_bound=None)` | `w_0 = exp(g_4(tau))` | `independent_screen`, `cumulant_screen`; zero-free interval assumed |
| `EmpiricalScreen(depths, weights)` | `w_0 = sum_i w_i exp(i tau depth_i)` | `independent_screen` (exact for the supplied discrete screen) |
| `LaplaceScreen(mean, sigma)` | `w_0 = exp(i tau mean) / (1 + (tau sigma)^2 / 2)` (`fig: screen shapes`) | `independent_screen`, `laplace_screen` |
| `GammaScreen(mean, sigma, shape=4, sign=1)` | `w_0 = exp(i tau mean) exp(-i s t sqrt(k)) (1 - i s t / sqrt(k))^(-k)`, `t = tau sigma` | `independent_screen`, `gamma_screen` |

`varphi_ref` and `s_varphi` are read from `Reference` by `build_basis`.
The Taylor degree must equal the index's maximum `b`; screens force
`max b = 0`. Screen hyper-parameters are baked into the basis; a fitted
screen uses the Taylor route with `gaussian_screen(index, mean, sigma,
fit_hyper=True)` (the `gaussian_depth` closure with free hyper-parameters)
or a rebuild.

## 6. Kernels (`kernels.py`, `harmonic.py`)

`Modes(I (n_ch,), V (n_ch,), P (n_weights, n_ch) complex)` are the channel
kernels at one `(gamma, B, mu, eta)`; `P` excludes `exp(2 i phi)`.
`ProjectedModes` are their Legendre projections per `(l, k)` pair, already
multiplied by `(2l+1)(2k+1)/4`, in `index.pairs` order. `build_basis`
takes their `(z_gamma, z_B)` Taylor tensors from
`HarmonicKernel.angular_taylor` for the harmonic kernel with
`derivatives="analytic"` (Section 6.1) and from nested `jax.jacfwd` of
`angular_projection` for every other kernel and for `derivatives="autodiff"`.

### 6.1 `HarmonicKernel`

`HarmonicKernel(m_max, *, n_nodes=None, n_outer=64, n_inner=64, n_mu=48,
n_eta=48, m_chunk=64, chunk_budget=CHUNK_BUDGET, tail_probe=None,
E_phys=None, quadrature="product", derivatives="analytic")`
implements `eq: channel kernel` and `eq: channel derivative coefficients`:
`H_{P,j} = sum_m Q_m R_j(nu_m) w(tau_m)`, `nu_m = m nu_B / D`.
Harmonics are traced floats `m = 1..m_max` batched inside `lax.map` steps.
`describe()` (the provenance kernel record) includes `chunk_budget` and
`derivatives`.

Angular projection, primary route (`quadrature="product"`): for each harmonic,
channel and sign the cell in `t = mu eta` where the line meets the channel
support is integrated with `t = sign v^4`, `v` on Gauss-Legendre nodes, and
the inner variable `log mu` from `log|t|` to `0`; the `mu < 0` half enters
through the parity factors `(1 +/- (-1)^(l+k))`. This resolves the
`1/|mu|` Jacobian of the double projection before parameter differentiation.
Because `R_j` vanishes to all orders at its support edges, the boundary
terms of the `(gamma, B)`-dependent cells vanish.
Automatic differentiation is the derivative of the computed values in
cells with `lo = 0` or `lo >= 0.1 hi`, except at an exact coincidence of a
channel edge with a line at `t = 0`: there the rule is not differentiable,
AD freezes the lower edge (zero tangent) and difference quotients grow like
`h^(-3/4)`. In cells with `0 < lo < 0.1 hi` (a
channel edge meeting a line near `t = 0`) the nodes follow the moving bounds
affinely in `t` with frozen node values (`RHO_SWITCH = 0.1` in
`_harmonic_cells.py`), which avoids the `lo^(-3/4)` node velocity of the
`v`-map; AD then gives the rule applied to the derivative of the
pulled-back integrand. Either way a derivative carries its own quadrature
error, estimated by `numerical` and not bounded; at 64
nodes the two node motions differ by 2.7e-6 relative at the switch. The
secondary route (`quadrature="tensor"`, `n_mu x n_eta`
Gauss-Legendre) serves the polynomial test kernel and the opt-in
product-versus-tensor route check (`build_basis(..., cross_route=True)` or
`convergence="full"`), recorded in `provenance.finite_checks`; it converges
slowly for derivative bases.

Narrow channels on the tensor route. The tensor nodes do not depend on the
channel support, and `Channels` masks its response outside the open
support. A channel with no node line `nu_m(mu_i, eta_k)` inside its
support at the reference therefore gets exactly zero columns, derivative
columns included, while lines meet that support on a set of positive
angular measure. This is strict, from the node geometry, up to rounding of
`nu_m` at a support edge. For a `bump` of centre `c` it holds for
half-widths `w <= w0 = min_{m,i,k} |nu_m(mu_i, eta_k) - c|`. `build_basis`
refuses the tensor route for such a channel
(`_basis_core.tensor_blind_channels`), and a rebuild on the tensor route
(the `numerical` estimate of a tensor basis, the route check of a product
basis) names it in its note. For `Channels.from_basis` the check covers
every reference channel, including one with a zero coefficient in every
row, and the refusal names such references so that they can be dropped. A line just inside an edge can still give a
response that underflows to zero, which the geometric test does not
detect.

Above `w0` the columns are nonzero but can be far from the product route.
The sweep below compares the two routes directly at `N = 0`
(`gamma0 = 20`, `B0 = 1` G, `c = 2 nu_B`, 22 log-spaced `w/c` from 1e-6
to 0.9, so each entry is resolved to a factor 1.9). The reference is the
product route at 32 outer and inner nodes, which agrees with 64 nodes to
1.5e-4 per column. The last two columns give the smallest `w/c` from which
the mass-column error stays below 10% and below 1e-3 for every larger
width:

| `n_mu x n_eta` | `w0 / c` | below 10% from | below 1e-3 from |
|---|---|---|---|
| 8 x 8 | 2.7e-3 | 0.47 | not reached |
| 16 x 16 | 8.9e-3 | 0.13 | not reached |
| 24 x 24 | 4.1e-3 | 0.066 | not reached |
| 32 x 32 | 6.8e-4 | 0.066 | 0.9 |
| 48 x 48 | 1.0e-3 | 0.034 | 0.47 |
| 64 x 64 | 5.9e-4 | 0.034 | 0.13 |
| 96 x 96 | 1.5e-4 | 0.018 | 0.066 |
| 128 x 128 | 2.7e-6 | 0.018 | 0.066 |
| 192 x 192 | 3.1e-5 | 0.0093 | 0.034 |
| 24 x 48 | 7.2e-4 | 0.066 | not reached |
| 12 x 96 | 1.0e-3 | 0.13 | not reached |

`w0` is irregular in the node counts. It is about `2.4 c / n^2` when the
`m = 2` line at `mu eta = x_min^2` is the nearest (`x_min` the smallest
positive node), and much smaller when a node product places another
harmonic near `c` (128 x 128). The 10% threshold sits at `n w/c = 1.5` to
2.3 with `n = min(n_mu, n_eta)`, and the 1e-3 threshold at `n w/c = 6` to 8
for `n >= 64`. Channels centred at `1.5 nu_B` and `3.3 nu_B` (24, 48 and 96
nodes) gave no mass-column error above 10% for `n w/c >= 1.5`. `build_basis`
on the tensor route therefore notes channels with `(nu_hi - nu_lo)/centre <
TENSOR_MIN_WIDTH / min(n_mu, n_eta)`, with `TENSOR_MIN_WIDTH = 4` (`w/c <
2/n` for a bump, `_basis_core.tensor_narrow_channels`). Every mass-column
error above 10% in these sweeps lay below that threshold. Below it, the
`numerical` estimate (the tensor route at 2x nodes) fell short of the
all-column error by up to a factor 2e4 (128 x 128 at `w/c = 3.7e-6`, where
a few node lines sit inside the support). Above it, wherever the
all-column error exceeded 1e-3, the estimate lay between 0.62 and 1.56
times that error (38 cells). These figures are sampled at one reference
and three centres, not bounds. Derivative columns converge more slowly. At
`N = 1` the all-column error stayed above 10% at every width for
`min(n_mu, n_eta) <= 32`, and it is not monotone in `w` for 48 to 96 nodes
(1.4 at 64 x 64 for `w/c = 0.47`, where the support edges map to lines
near `mu eta = 0`). `tests/model/test_tensor_route_blind.py` pins both
sides of `w0`, the extreme widths and the note threshold. The sweep itself
is not part of the suite.

Bessel functions: `harmonic_lines` needs `J_{m-1}`, `J_{m+1}` and `J_m'`
at `x = m beta sin(theta) / D`. `syncem.bessel.bessel_jn_neighbours`
evaluates all three with one periodic trapezoid rule on the order-`m`
contour: the order-`k` integrand is `exp(-k a) E e^{i(phi + (k - m) t)}`, so
the three integrands share `cos(phi)`, `sin(phi)` and `E` (three
transcendentals per node instead of nine). The contour-shift identity is
exact for every integer order because the integrand is entire and
periodic, so no fallback to separate contours is needed; precision is
checked against SciPy `jv`/`jvp` for `m` in {1, 2, 16, 48, 112, 240, 496,
1008}, `x` from 1e-8 to the resolution edge (relative 2e-12), not bounded.
`bessel_jn_and_prime` is unchanged.

Memory `[extension]`: one `lax.map` step of `angular_projection`,
`angular_taylor` and the harmonic tail probe holds at most
`max(chunk_budget, n_nodes)` primal Bessel integrand values, one angular
point of one harmonic being the floor (`CHUNK_BUDGET = 2^20`, defined in
`_harmonic_cells`; `m_chunk` is an upper cap on harmonics per step). `_harmonic_cells.chunk_plan(points, n_nodes, m_chunk,
budget)` returns `(harmonics, block)` with `harmonics * block * n_nodes <=
max(budget, n_nodes)`, and `sum_point_blocks` sums the flattened
`(2, n_outer, n_inner)` product cells or the `(n_mu, n_eta)` tensor nodes in
checkpointed point blocks (padding masked to zero). At the benchmark the
plan is one harmonic and two point blocks per step. Blocking changes only
the summation order. The harmonic tail probe blocks its samples under the
same budget (`_harmonic_tail.sample_plan`). `for_tangents(t)` returns a copy
with `chunk_budget // t`, which the basis build (`_basis_taylor`) uses for
its nested `jacfwd`, where each tangent carries `n_nodes` values per point;
the budget counts primal values only, so a caller that nests `jacfwd`
without it holds a multiple of the budget. The nested-`jacfwd` remainder
probe divides by `4^q` only for `derivatives="autodiff"`; with the
analytic rule the tangents do not pass through the Bessel quadrature, and
the division made that probe 1.8 to 2.5 times slower for a peak lower by
12 to 24 % (Section 8). `channel_modes` plans for one
point, so vmapped over `S` samples it holds `S` times that:
`direct_channel_average` caps its `lax.map` batch by
`_direct.sample_batch`, which applies the kernel's
`samples_per_step(channels, requested) = max(1, min(requested,
chunk_budget // (h n_nodes)))` (`h` harmonics per step of the one-point
plan; 102 samples for `HarmonicKernel(40)` at the default budget).
`batch_size` of `direct_channel_average` is an upper cap. For the benchmark
channels, `S = 4096` and `batch_size = 1024`, peak RSS fell from 0.72 to
0.54 GB (JAX 0.10.0) and from 1.23 to 0.63 GB (JAX 0.10.2); the time rose
from 1.3 to 1.9 s, and a larger `chunk_budget` restores it at the old memory.

Derivatives: `derivatives="analytic"` (default) computes the Taylor tensors
`{(r, s): d^r_{z_gamma} d^s_{z_B}}` of the projected modes
(`angular_taylor(channels, gamma0, B0, *, scales, ..., order, orders=None)`)
without any tangent through the Bessel quadrature. One band of orders
`J_{m+k}`, `|k| <= width`, per point (`_bessel_recurrence.bessel_band`, one
contour) gives the Taylor polynomial of `(J_{m-1}, J_{m+1}, J_m')` in
`x - x0` through the recurrence `J_n' = (J_{n-1} - J_{n+1}) / 2`; the
per-point streams and the Legendre tables of the moving nodes are
differentiated by nested `jacfwd` with that polynomial, and the contraction
`sum_p q P_l P_k` is assembled by the Leibniz rule (`_harmonic_taylor`).
Node motion in `(gamma, B)` through `product_cells` is differentiated as
before, affine cells included. A split in which only `gamma` tangents
reach the Bessel evaluation and the `B` derivatives are assembled from
`B^2`, `R_j(nu_m)` and `w(tau_m)` at fixed Bessel values does not reproduce
the rule derivative: the product-cell nodes depend on `nu_B` (so on `B`),
which moves `(mu, eta)` and therefore `x`, and a frozen-node `B` derivative
differs from the rule derivative by quadrature error. The recurrence route
treats `gamma` and `B` alike.
`derivatives="autodiff"` nests `jacfwd` of `angular_projection` through the
quadrature and the contraction: the 0.2.0 structure, on the shared-contour
rule `bessel_jn_neighbours` instead of one contour per order, so it is not
bit-identical to 0.2.0. The two are the same AD of the same program (node
motion included) and agree within 1e-12 per Stokes block and per
derivative order at `gamma0 in {1.01, 2, 20, 50}` x `B0 in {1e-2, 10, 100}`
G, `N = 0..3`, on both angular routes. The channel centres of the
`gamma0 = 20` and `50` corners moved from 8 and 10 to 8.3 and 10.3, off the
edge-line coincidence, so lower-edge node motion is exercised;
`test_analytic_bases_equal_nested_autodiff_at_an_edge_line_coincidence`
keeps one coincidence case (`gamma0 = 50`, centre 10). Where the rule is
not differentiable (above) neither path is the derivative of the computed
values. Where autodiff of the shifted contour is inaccurate
(`|x| << m` at small `m`; at `m = 1`, `x = 1e-4` the third derivative is off
by more than 1e-3, and at `x = 1e-6` by more than its own size; the
separate contours of 0.2.0 also break down there, with different errors)
the recurrence matches SciPy to 1e-8; at `x = 0` it gives
the analytic derivative where 0.2.0 gave 0 (`harmonic_lines` has
`dx = 0` there, so bases are unchanged).

Peak RSS and time of `build_basis` at benchmark size (`HarmonicKernel(40)`,
the benchmark channels, `Truncation(8, 8, N)`, 64 x 64 product cells,
`convergence=False`, `/usr/bin/time -l`; one shared CPU machine, so times
are noisy; JAX 0.10.0 / 0.10.2):

| `N` | 0.2.0 | 0.3.0 `"analytic"` | 0.3.0 `"autodiff"` |
|---|---|---|---|
| 0 | 1.6 GB / not measured | 0.44 GB, 1.9 s / 0.49 GB, 1.8 s | 0.44 GB, 1.8 s / 0.50 GB, 1.7 s |
| 1 | 4.3 GB / not measured | 0.52 GB, 2.4 s / 0.54 GB, 2.5 s | 0.56 GB, 3.3 s / 0.68 GB, 3.8 s |
| 2 | 10.9 GB, 20.0 s / 45.6 GB, 32.6 s | 0.82 GB, 6.5 s / 0.93 GB, 7.4 s | 0.98 GB, 10.6 s / 1.40 GB, 11.3 s |
| 3 | not measured | 2.82 GB, 32.3 s / 3.44 GB, 25.9 s | 2.05 GB, 59 s / 3.07 GB, 66 s |

The `"autodiff"` entries for `N <= 2` were measured before `for_tangents`
divided its budget; the `N = 3` entry after. At `N = 3` the analytic path's
peak is XLA compile memory (runtime temporaries 70 MB), which the chunk
budget does not reduce; `N = 4` was not measured and may exceed 4 GB with
JAX 0.10.2. XLA
temporaries of the reverse-mode memory test (`m_max = 40`, three channels,
`Truncation(2, 2, 1)`, 64 nodes; `jacfwd` / `grad`): 0.2.0 6.7 / 5.8 GB
(JAX 0.10.0) and 25.3 / 26.0 GB (JAX 0.10.2); 0.3.0 33 / 33 MB and 33 / 40 MB.
Budget scan at `N = 2` (B's chunking before the recurrence route, JAX 0.10.0 /
0.10.2): `2^18` 0.76 / 0.95 GB, `2^20` 0.96 / 1.39 GB, `2^22` 1.86 / 3.38 GB,
with times within noise; the default `2^20` is kept.

`physical_error` is `unbounded` with the note "vacuum helical-orbit,
pure-rotation reference; zero only if declared" unless `E_phys` is supplied.
`truncation_error` is a zero `bound` when `m_max >= required_m_max`, every
channel is compact and no emitting sample (weight > 0, `B > 0`) lies
outside the declared `Support` (`gamma <= gamma_hi`, `B >= B_lo`, relative
slack 1e-12). The support condition is checked only on concrete samples; the
note says whether it was checked, and without samples (as in `build_basis`)
or under tracing it records the hypothesis as unchecked.
`predict(samples=..., kernel=...)` and `direct_channel_average` call
`truncation_error` on their samples, so the check runs on both routes. A sample outside
the support, or `m_max < required_m_max`, gives an `estimate` from
`tail_probe` extra harmonics on supplied samples (or at the reference
point, noted) when `tail_probe` is set, and `unbounded` otherwise; the note
names the violating variable and its range.

### 6.2 `ContinuumKernel`

`ContinuumKernel(*, pitch="isotropic", n_nodes_F=128, tail_cutoff=50.0, x_min=1e-6, E_phys=None,
n_eta=48, chunk_budget=CHUNK_BUDGET)`
implements `eq: directional continuum`: `K_I = A F(x)`, `K_Q = -A G(x)`,
`B_perp = B sqrt(1 - eta^2)`, `x = nu / (a_B gamma^2)`; `channel_modes` sums
`w_n R_j(nu_n) K_S(nu_n) w(2 (c/nu_n)^2)` over the channel's quadrature
nodes. The default `pitch="isotropic"` uses the `uniform_mu` closure and
requires `L_mu = 0`. With `pitch="joint"`, the physical kernel is the
distribution `2 delta(mu-eta) K(eta)`. Its coefficient for each retained
pair is `(2l+1)(2k+1)/2` times the integral of
`P_l(eta) P_k(eta) K(eta)` over the full cosine range. Direct averages
use the conditional pitch density on the diagonal with the marginal
distribution of the remaining coordinates. The finite basis uses joint
angular moments and leaves unresolved angular structure in the remainder.
The joint projection requires `n_eta > max(L_mu, L_eta)`. Both routes model
`I` and linear polarisation. The beaming limit requires `gamma sin(theta) >> 1`
and a conditional pitch density that varies little over an angular width of
order `1/gamma` about the viewing angle at fixed remaining coordinates,
including Faraday depth. Comparing with a harmonic spectrum also requires
channels that average over many lines. At this order `V = 0`.
The numerical refinement and derivative probes use the pitch model recorded
in the basis. `x < x_min` is a value error.
`truncation_error` is `not_applicable`; the finite `F`/`G` tail bound at
`(gamma0, B0, eta = 0)` enters the `numerical` slot on the mass column
`(0,0,0,0,0)`, so `predict` multiplies it by `|m_0|` in isotropic mode. Joint mode measures the change under refinement of the tail cutoff on each column.

Memory `[extension]`: `chunk_budget` bounds the `F`/`G` cosh-integral
values of one `lax.map` step. `angular_projection` runs its `eta` nodes in
blocks of `eta_block(channels) = max(1, min(n_eta, chunk_budget // (2 n_ch
n_nu n_nodes_F)))` through `sum_point_blocks` (checkpointed, padding
masked), with the Legendre weights folded in per block;
`samples_per_step` caps a caller that vmaps `channel_modes`
(`direct_channel_average`), and `for_tangents` divides the budget for
nested `jacfwd` (the basis build at `N = 2` uses `chunk_budget // 9`). One
`eta` node or one sample is the floor, which can exceed a very small
budget. `describe()` records `chunk_budget`. Against the unblocked code the
bases agree within 6.6e-16 per block, the probe envelopes within 7.7e-15,
the direct averages exactly; the refined-rule `numerical` term, a
difference of two bases, changes by 2e-9 of itself (1e-15 of the basis
block). The refined kernel of the convergence rebuild
(`_basis_core.refined`) keeps the caller's `chunk_budget`. The
nested-`jacfwd` remainder probe runs the projection with
`for_tangents(4^q)` at nesting order `q`, and `angular_residual` caps its
sample batch by `samples_per_step` and projects with
`for_tangents(batch)` (Section 8). Peak RSS and wall time of README
example (b), whole example (JAX 0.10.0 / 0.10.2): 6.71 / 27.07 GB without
the budget; 1.92 / 5.06 GB with the continuum budget alone, when the
unbudgeted order-3 `jacfwd` probe held 1.85 / 4.97 GB; 1.16 GB, 14.7 s /
1.79 GB, 14.4 s with the probe budgeted. Its basis build fell from
4.23 / 11.87 GB to 0.65 / 0.88 GB. Example (d): 4.55 / 12.22 GB without
the budget, 2.92 / 3.13 GB with it, when the example script's vmap of
`kernel.kernels` over every ray held 2.5 GB; 0.85 GB, 7.1 s / 1.12 GB,
7.3 s with that map batched by `samples_per_step(channels, 256)`. The
final figures are serial runs on an otherwise idle machine; the probe
outputs agree with the unbudgeted code to 2.2e-15 relative.

### 6.3 `PolynomialTestKernel` `[extension, test oracle]`

A polynomial in `z` of degree `<= N` times Legendre polynomials of degree
`<= L`, times `w(tau)` at fixed line positions. Its finite response is exact,
so it tests index bookkeeping, the `C` layout, factorials and `to_dict`
round trips independently of Bessel numerics.

### 6.4 Regimes and the refusal rule

`required_m_max(support, channels) = ceil((1 + beta_max) nu_hi,max / nu_B,min)`
with `nu_B,min = e B_min / (2 pi gamma_max m_e c)` is the largest harmonic
that can meet any channel on the declared support (the manuscript's
`harmonic_cutoff`). `build_basis` refuses `m_max < required_m_max` unless
`allow_truncated=True`, and names `ContinuumKernel` in the message.

| regime | kernel | notes |
|---|---|---|
| `gamma` up to a few tens, `m` up to about 1e3 | `HarmonicKernel` | the manuscript's benchmark: `gamma0 = 20`, `m <= 40` |
| Galactic (`B ~ 5 uG`, `gamma ~ 1e4`, `nu ~ 1 GHz`, `m ~ 7e11`) | `ContinuumKernel` only | isotropic or joint pitch. `physical_kernel` stays `unbounded` because the continuum replacement is not bounded against the harmonic reference |

Measured costs of 0.2.0 (CPU, one machine; not remeasured for 0.3.0):
harmonic product quadrature with `m_max = 40`, three bump channels,
`L = 2`: value 0.9 s per call at 64 x 64 nodes; jit-compiled Jacobian at
32 x 32 about 1 s, Hessian 2.2 s, third order 5.8 s (compile 11 s).
Continuum kernel: sub-second. Section 6.1 has the 0.3.0 basis costs.

## 7. Statistics and assumptions (`moments.py`, `assumptions.py`)

`Reference(gamma0, B0, depth_ref=0.0, scales=(1, 1, 1))`: traced leaves,
`gamma0 > 1`, `B0 > 0` (Gauss), `depth_ref` in rad/m^2, positive scales.
`Support(gamma=(lo, hi), B=(lo, hi), depth=(lo, hi), truncated=None)`:
`None` leaves `excluded_tail` unbounded; `False` declares the population
complete (`declared_zero`); `True` makes the tail a required input and the
amplitude counts the retained column only. `PopulationSamples(gamma, B, mu,
eta, phi, depth, weights)` is a discrete measure with weights normalised on
use. `JointMoments(index, m0, m2, reference, m0_ext, assumptions,
discrepancy)` implements `eq: explicit joint moments` with `from_samples`,
`from_vector` (checks `m[0] == 1`), `to_vector`, `get(h, l, k, r, s, b)` and
`to_raw_displacements`.

### 7.1 Factorisations

Variables `VARS = (gamma, B, mu, eta, phi, depth)`. Every row is the average
of the product monomial
`chi = z_gamma^r z_B^s P_l(mu) P_k(eta) e^{i h phi} z_varphi^b`. For a
partition `G` of `VARS` into groups,

```
M^{(h)}_{lk;rsb} = prod_{g in G} < prod_{v in g} f_v(row) >_g
```

with `f_gamma = z_gamma^r`, `f_B = z_B^s`, `f_mu = P_l(mu)`, `f_eta = P_k(eta)`,
`f_phi = e^{i h phi}`, `f_depth = z_varphi^b`. Special cases:

| partition | formula | manuscript |
|---|---|---|
| `{depth} \| rest` | `M^{(h)}_{lk;rsb} = M^{(h)}_{lk;rs0} m_b`, `m_b = <z_varphi^b>` | `eq: independent screen moments` |
| `{B} \| rest` | `<P_l P_k e^{ih phi} z_gamma^r z_varphi^b> <z_B^s>` | |
| `{phi} \| rest` | `M2 = m_phi M0_ext`, `m_phi = <e^{2i phi}>` | `[extension]` constant conditional circular moment over all other variables (weaker than independence); the energy-moment case is the single azimuth factor of `sec: classical forward` |
| `{mu} \| rest` with `uniform_mu` | `<P_l(mu) ...> = 0` for `l >= 1` | isotropic pitch |
| `{mu, eta} \| {gamma, B, phi, depth}` | `M^{(h)}_{lk;rsb} = a_lk / ((2l+1)(2k+1)) <e^{ih phi} z_gamma^r z_B^s z_varphi^b>` | `eq: uncoupled moments` (constant `a_lk` of `eq: conditional legendre coefficients`) |
| six singletons | product of marginal tables | fully independent |

### 7.2 `ParameterMap`

`ParameterMap.build(index, factorisation, closures=(), *, discrepancy=None,
name=None, label="[extension]", free_hyper=(), nodes=None)` (the named
constructors below call it; the raw dataclass also needs the computed
`tables_spec` and `gathers`): per group,
the distinct nonconstant projections of the rows of `m` onto that group's
variables form its free table (static, built at construction); rows whose
closed factor is exactly zero (`uniform_mu` with `l > 0`, `uniform_eta`
with `k > 0`, `uniform_phi` with `h = 2`, and the rows a symmetry closure
drops group by group, Section 7.4) are removed
before tables are formed; reconstruction is a product of static gathers.
`h0_ext` rows are reconstructed whenever their projections are covered by the
free tables. Methods: `n_free()`, `labels()`, `is_affine()` (at most one
group has a free table, no fitted hyper-parameters, not nodal),
`affine_pieces(reference=...)` giving `m = P theta + c`, `__call__(theta,
reference) -> JointMoments`, `project(full, amplitude=None) -> Parameters`,
`constraint_residual(full)` (signed `m_full - m(project(full))`),
`assume(*others)` and `record() -> AssumptionRecord`. The record does not
depend on `theta`: a closure whose hyper-parameters are fitted (listed in
`free_hyper`) is recorded with `closure_kind` `"<kind> (fitted)"` (for example
`"gaussian_depth (fitted)"`) and one shared `NaN` placeholder per packed
hyper-parameter, so `JointMoments.assumptions`, a static field, is the same
for every `theta`, eagerly and under tracing (`jax.tree.map` across fits,
`jnp.stack` of draws and one `filter_jit` trace all work). Non-fitted
closures keep their constructor values. The fitted values are in `theta`
and in the provenance note "fitted hyper-parameters of '<map>' (the
AssumptionRecord holds NaN placeholders for them): ..." of the `FitResult`
and of `FitResult.prediction`. Closures:
`uniform_mu`, `uniform_eta`, `uniform_phi`, `gaussian_depth`,
`cumulant_depth`, `delta`, `fixed_table`, and the symmetry closures
`pitch_symmetric`, `field_reversal_symmetric` (Section 7.4). The three
uniform closures close a singleton group (`mu`, `eta`, `phi`) and drop the
rows with `l >= 1`, `k >= 1` and `h = 2` before the tables are formed.

Free parameters at `(L_mu, L_eta, N) = (2, 2, 2)` (the unit moment excluded):

| constructor | groups | free |
|---|---|---|
| `no_assumption` | one group | 153 |
| `independent_screen` | `{depth} \| rest` | 53 + 60 + 2 = 115 |
| `gaussian_screen(mean, sigma)` | `{depth}` closed Gaussian | 113 (+2 if `fit_hyper=True`) |
| `field_independent` | `{B} \| rest` | 26 + 60 + 2 = 88 |
| `azimuth_separable` | `{phi} \| rest` | 73 + 2 = 75 |
| `isotropic_pitch` | `{mu}` closed uniform | 17 + 40 = 57 |
| `independent_screen + azimuth_separable` | | 57 |
| `fully_independent` | six singletons | `N_gamma + N_B + max_b + L_mu + L_eta + 2 = 12` with `(N_gamma, N_B, max_b) = truncation.caps()` (`2N + max_b + ...` uncapped; `max_b = N`, or `depth_degree` in the `[extension]` depth-degree layout) |
| `nodal(index, nodes)` | nonnegative weights on fixed nodes (softmax of logits) | number of nodes |
| `pitch_symmetric` | one group, odd-`l` rows dropped | 115 |
| `field_reversal_symmetric` | one group, odd-`l + k` rows dropped | 129 |
| `pitch_symmetric + field_reversal_symmetric` | | 103 |
| `fully_independent + field_reversal_symmetric` | six singletons, odd `l` and odd `k` dropped | 10 |
| `angles_independent` | `{mu, eta} \| {gamma, B, phi, depth}`, both free (bilinear) | 8 + 25 = 33 |
| `known_angles(table)` | `{mu, eta}` closed by `fixed_table` | 25 |
| `uniform_field_direction` | `{eta}` closed uniform | 57 |
| `uniform_azimuth` | `{phi}` closed uniform | 53 |
| `known_field(B)` | `{B}` closed by `delta` | 86 |

`Factorisation(groups=...)` builds a generic partition `[extension]`.

### 7.3 Discrepancy allowance

An assumption's discrepancy has four explicit sources; otherwise it is
`unbounded`:

1. `ParameterMap.discrepancy` at moment level, propagated as `A |C| Delta`.
   `predict` attributes it to the first `AssumptionRecord` of the moments;
   every further record is `unbounded`. Moments without an assumption
   record add it to `statistical_input`. `assume(*others)` keeps an input
   map's discrepancy only when the other maps add no constraint (the
   refined groups and closures equal that map's own); otherwise the
   combined map carries `None` (`unbounded`) and needs its own allowance,
   for example `ParameterMap.build(..., discrepancy=...)` on the combined
   map or `JointMoments.from_samples(parameter_map=combined,
   discrepancy="measured")`.
2. The bound helpers in `bounds.py`:
   `screen_factorisation_bound(sigma_P_in, Phi_R_abs_min)` (`[extension]`
   bound `sigma_P sqrt(1 - |Phi_R|^2)` on the covariance omitted by an
   independent-screen factorisation) takes per-line arrays
   `(n_ch, n_line)`, `sigma_m` the ray standard deviation of
   `|R_j(nu_m)| P_m` and `Phi_m = |<exp(i tau_m R)>|`, and returns
   `sum_m sigma_m sqrt(1 - |Phi_m|^2)`; the `(n_ch,)` form takes
   `sigma = sum_m |R_j(nu_m)| sigma_{P_m}` (`int |R_j| sigma_{P(nu)} dnu` for
   a continuum) and `Phi = min_m |Phi_R|`. The standard deviation of the
   channel-summed incident polarisation is not a valid input.
   `azimuth_factorisation_bound(sigma_F, m_phi_abs)` (`[extension]` bound
   `sigma_F sqrt(1 - |m_phi|^2)` on the covariance omitted by a constant
   circular moment; `(n_ch,)` only, `P` column, zeros in `I, V`).
   Both take `amplitude=` (default 1) and return a Stokes-unit
   `ErrorTerm` of kind `bound` for the caller's inputs; pass it to
   `predict` or `direct_channel_average` through `assumption_allowances`
   (item 4). Nothing checks that `sigma` and `Phi` are the population's
   statistics.
3. `JointMoments.from_samples(..., parameter_map=pm, discrepancy="measured")`
   stores `|m_joint - m_fac|` with `kind="measured"` (opt-in).
4. `predict(..., assumption_allowances={name: ErrorTerm})` and the same
   keyword of `direct_channel_average` replace the term of a named
   assumption, forced or moment-level, with a caller-supplied allowance in
   Stokes units (the amplitude included, as
   `screen_factorisation_bound(..., amplitude=N_src)` returns it). The value
   broadcasts to `(n_ch, 4)`; the allowance keeps its kind and value, its
   note is prefixed "allowance supplied by caller", and the provenance gets
   one note per allowance. An unknown name, a non-`ErrorTerm`, a value
   that does not broadcast or the kind `not_applicable` raises `ValueError`. When the first record's
   term is replaced, the moment-level discrepancy is not propagated (a
   provenance note says so). The amplitude cross term divides a Stokes-unit
   allowance by `N_src`. Nothing checks that the allowance holds.

Assumptions forced by the basis (screen routes: `independent_screen` and
`<shape>_screen`; `ContinuumKernel(pitch="isotropic")`: `isotropic_pitch`) are `unbounded` in
`predict` and `direct_channel_average` unless the caller supplies an
allowance. They override a
moment-level term of the same name, because the retained moments (`b = 0`
rows on screen routes, `L_mu = 0` rows for the continuum kernel) do not
resolve the variables they constrain; the provenance notes that the
moment-level discrepancy was not propagated.

Without allowances a screen-route or continuum prediction has an
`unbounded` total. With an allowance for every forced record the total is
finite once every other slot is valued. README example (d) replaces both
forced terms of a continuum screen route (`screen_factorisation_bound` for
`independent_screen`, a declared zero for `isotropic_pitch` on a population
uniform in `mu`); its total stays `unbounded` because `basis_remainder`,
`physical_kernel`, `excluded_tail` and `depth_model` are not supplied.

The forward path never projects a full tensor onto a factorised set on its
own.

### 7.4 Symmetry assumptions `[extension]`

`pitch_symmetric(index)` and `field_reversal_symmetric(index)` declare a
symmetry of the population measure. Each is one group over all of `VARS`
with a closure of the same kind and the empty variable group, so no
independence is assumed and no marginal is closed; the closure only drops
rows (`_factor.drops_row`), as `uniform_mu` drops `l > 0`.

Combined with a factorisation (`assume`), the symmetry is applied per group
of the partition. Each symmetry acts one variable at a time: pitch symmetry
flips `mu`; field reversal flips `mu` and `eta` and shifts `phi` by `pi`,
and `e^{i h pi} = 1` for `h in {0, 2}` (`_factor.FLIPPED`). Under the
product measure `p = prod_G p_G` the symmetry maps every group to itself,
so the marginal of `p o g` on `G` is `p_G o g_G`, and the joint invariance
holds exactly when every group marginal is invariant. A group factor whose
flipped exponents have an odd sum is then zero, and so is every row that
contains it. With one group this is the joint rule below (odd `l`; odd
`l + k`). When `mu` and `eta` are in different groups, field reversal drops
the rows with odd `l` or odd `k`, so no free table keeps `<P_odd(mu)>` or
`<P_odd(eta)>`, and the map can only represent populations that satisfy
its own declaration. Free counts: `fully_independent` with field reversal
has 10 at `(2, 2, 2)` and 16 at `(8, 8, 2)` (12 and 24 without; at
each case `ceil(L_mu/2) + ceil(L_eta/2)` fewer); the
partition `{eta} | rest` with field reversal has 52 at `(2, 2, 2)` (79
without). An exact product population with mirrored `mu` and `eta`
marginals is reproduced to 1e-14 relative and the Jacobian rank equals
`n_free` (`test_symmetry_factorisation.py`). A `delta` or `fixed_table`
closure whose own marginal is not symmetric is accepted with a symmetry:
only its even entries enter, so the map represents the symmetrised
marginal. Both assumptions are recorded and nothing checks the
combination.

A `fixed_table` combined with a symmetry always takes the full table: the
shape it has in the same partition without the symmetry closures (for
example `(2,)` for `('mu',)` at `(2, 2, 2)`). `_factor.symmetrised_tables`
returns, per closure, the full length, the kept positions and a note;
`_project.prepare` checks the full shape, `ParameterMap.symmetrised` (a
static field filled by `build`) holds the trims, and `_project.group_tables`
gathers the kept positions with static indices before `closure_table`, so
the map stays traceable under `jit`. Only the kept entries enter the
moments. The ignored entries are those the symmetry sets to zero (odd
flipped exponents on the group) and any entry no kept row uses; their
values do not change the moments. `build` and `assume` accept the same
input and give identical table specifications, gathers, labels, records
and bitwise-equal moments (`test_symmetry_fixed_table.py`). The reduced
table is refused on both routes, because `assume` builds the map without
the symmetry first, and that map needs the full table; the error names the
full shape and the dropped entries, e.g. "fixed_table on ('mu',) needs
shape (2,) (full table, symmetrised: dropped <P_1(mu)>)". The record keeps
the full input table in `hyper`, and `closure_kind` carries the note, e.g.
`fixed_table (full table, symmetrised: dropped <P_1(mu)>)+field_reversal_symmetric`.
Two records whose tables differ only in dropped entries are different,
although their moments are equal, so `_project.same_closure` treats such
closures as conflicting in `assume`. Groups where the symmetry drops no
entry (for example `gamma`) keep their previous table shape.

* Pitch symmetry: the measure is invariant under `mu -> -mu` with
  `(gamma, B, eta, phi, depth)` fixed. Since `P_l(-mu) = (-1)^l P_l(mu)`,
  every moment with odd `l` vanishes; those rows are removed from the free
  table.
* Field reversal: the measure is invariant under `B -> -B` with the
  electrons fixed. The pitch cosine and the viewing cosine change sign and
  the sky azimuth of the field turns by `pi`:
  `(mu, eta, phi) -> (-mu, -eta, phi + pi)` at fixed `(gamma, B, depth)`.
  `e^{2i phi}` is invariant and `P_l(-mu) P_k(-eta) = (-1)^{l+k} P_l P_k`,
  so every moment with odd `l + k` vanishes. With `parity=True` those are
  only `h0` rows, which carry the `V` basis (`parity_V`), so the finite `V`
  response is exactly zero.
* The reversal is local. It acts at fixed Faraday depth. Reversing the field
  along the whole line of sight would also reverse the sign of the Faraday
  depth, which this declaration does not model.

Both combine with each other and with the factorisations through
`assume()` (symmetry closures merge by kind and are never split). The
records carry the label `[extension]` and an `unbounded` discrepancy by
default; `JointMoments.from_samples(..., discrepancy="measured")` stores
`|m_joint - m_fac|`, which is `|m_joint|` on the dropped rows and 0
elsewhere. Free parameters (unit moment excluded): at `(2, 2, 2)` 153
without an assumption, 115 pitch, 129 field reversal, 103 both; at
`(8, 8, 2)` 1305, 769, 1065 and 649. A population with the declared symmetry
gives exact zeros on the dropped rows, and its prediction equals the joint
one to 1e-13 (`test_symmetry_assumptions.py`).

### 7.5 Field averaging in the 0.8 interface

The moment lattice in the 0.8 interface can average a declared field law or
resolve field strength on cells. A specified law conditional on a resolved
parent contributes through the quadrature at that parent's nodes. The role
planner checks that the lattice retains parents of resolved laws. Explicit
`average=` can replace a conditional dependence by a specified parent
marginal and adds the assumption to the result ledger.

The following describes the single-reference interface introduced before the moment lattice.

A kernel averaged over a declared distribution of `B`
(`FieldAveragedKernel`, with `max_orders=(None, 0, None)` forced) was
designed and not implemented. It would require `B` to be independent of
`(gamma, mu, eta, phi, depth)` under the electron-number measure, with a
known distribution. In the target populations the field strength is
correlated with the electron energy (synchrotron losses scale as
`B^2 gamma^2`), with the Faraday depth (which integrates `n_e B_par`) and with
the field direction, so the route would rest on an assumption that does not
hold there. Per-variable caps (`max_orders` with a small `N_B`, Section
3.1) reduce the cost of the `B` direction and keep the joint moments.

### 7.6 Named assumptions and the `assumptions=` keyword `[extension]`

The manuscript has two cases for the angular statistics. In the coupled
case, `eq: conditional legendre coefficients`, the coefficients
`a_lk(gamma, B, phi, Psi)` vary with the four conditioning variables and
every retained moment is free (`no_assumption`). In the uncoupled case the
`a_lk` are constants, and `eq: uncoupled moments` factorises every moment
into `a_lk / ((2l+1)(2k+1))` times a non-angular moment. This is the
partition `{mu, eta} | {gamma, B, phi, depth}`:

* `angles_independent(index)`: both tables free. At `(2, 2, 2)` there are 8
  angular and 25 non-angular parameters; at `(8, 8, 2)` 80 and 25 (the 410
  polarisation rows use 41 of the angular entries and the 10 non-angular
  `(r, s, b)`, as the manuscript counts). The moments are bilinear, so the
  map is not affine.
* `known_angles(index, table=None, *, a_lk=None)`: the angular group closed
  by a `fixed_table`. `angular_table(index, a_lk=None)` returns the table in
  the `tables_spec` order of the angular group, `a_lk[l, k] / ((2l+1)(2k+1))`
  for an `(L_mu + 1, L_eta + 1)` array with `a_lk[0, 0] = 1` (checked when
  concrete; traceable). `a_lk=None` gives zeros: isotropic pitch and
  uniform `eta`. The azimuth is not constrained, so the 20 `h = 2`
  parameters stay free; an isotropic field direction also needs
  `uniform_azimuth` (5 free parameters at `(2, 2, 2)` and `(8, 8, 2)`).
  The map is affine; it has 25 free parameters at `(2, 2, 2)`, at
  `(8, 8, 2)` and at `(0, 2, 2)` with `(I, Q)`. With the zero table it has
  the same labels, affine pieces and moments as
  `isotropic_pitch(index).assume(uniform_field_direction(index))`, and
  with `uniform_azimuth` added to both the same as the three uniform
  closures (`test_assumptions_keyword.py` compares them with exact
  equality).

Three further constructors close one variable:
`uniform_field_direction` (`{eta} | rest`, closure `uniform_eta`, rows with
`k >= 1` dropped), `uniform_azimuth` (`{phi} | rest`, closure
`uniform_phi`, every `h = 2` row dropped, so the finite `Q, U` response is
zero) and `known_field(index, B)` (`{B} | rest`, a `delta` closure at `B`
in Gauss). An isotropic field direction is `uniform_field_direction` and
`uniform_azimuth` together. A zero `fixed_table` on `eta` or `phi` gives the
same moments but keeps 20 parameters at `(2, 2, 2)` (77 and 73 instead of
57 and 53) that multiply a zero factor and are not identified; the static
drop removes them.

`declare(index, assumptions, *, discrepancy=None) -> ParameterMap` builds a
map from a name of `ASSUMPTIONS`, an `Assume(name, **params)` (for example
`Assume("known_field", B=5e-6)` or `Assume("known_angles", a_lk=a)`) or a
tuple of them. `ASSUMPTIONS` is a read-only mapping from the names of the
named constructors above and in Section 7.2 (except `nodal`, which `assume`
cannot combine) to their builders. A tuple is combined with
`ParameterMap.assume` in the order of `ASSUMPTIONS`, not the order given:
the common refinement does not depend on the order, and the combined name
`"a+b"` (the record name and the key of `assumption_allowances`) does not
either. A repeated name, an unknown name, missing builder parameters or a
conflict raises `ValueError`. So does a concrete known table with a nonzero
entry that a declared symmetry sets to zero, for example `known_angles`
with `a_lk[1, 0] != 0` and `pitch_symmetric`: `ParameterMap.build` and
`assume` take that table as its symmetrised marginal and ignore the entry
(Section 7.4), but a declaration that states both is contradictory. The
error names the entry; traced tables are not checked. A combined map
keeps the rule of Section 7.3, item 1: it carries no discrepancy, so its
budget term is `unbounded`, unless `declare(..., discrepancy=ErrorTerm)`
supplies one for the combination.

The keyword `assumptions=` of `fit_linear`, `fit_combinations`,
`LogDensity`, `JointMoments.from_samples` and `SpectralBasis.constrained`
calls `declare(basis.index, ...)` (or `declare(index, ...)`); it is
mutually exclusive with `parameter_map` (`ValueError` when both are given).
The linear routes need an affine map. When closing the angular group would
make the map affine (exactly two free groups, one of them `{mu, eta}`, and
no fitted hyper-parameters; `angles_independent` alone or with closed
groups or a symmetry) the error names `known_angles(...)` and `fit_bfgs` on
`LogDensity(basis, data, assumptions=...)`; otherwise it names `fit_bfgs`
only. `LogDensity` is the route for the bilinear map itself; `Transform`
takes a map, not names (it has no index), so a custom transform is built on
`declare(basis.index, ...)`. `SpectralBasis.constrained(parameter_map)`
returns `(C P, C c, labels)` of an affine map, the constrained linear basis
that `fit_combinations` forms internally. A `CombinationFit` from a map now
lists the map's record in its provenance. Every named assumption is one
`AssumptionRecord` named as above and one budget term `assumption:<name>`,
`unbounded` unless `from_samples(..., discrepancy="measured")` measured it,
`declare(..., discrepancy=)` supplied it or `predict(...,
assumption_allowances={name: ErrorTerm})` replaces it. Nothing here checks
that a population satisfies a declared assumption.

## 8. Error budget (`errors.py`)

`ErrorTerm(value, kind, note, manuscript_term)`: `value` is a nonnegative
envelope `(n_ch, 4)` (or broadcastable) in channel Stokes units, `None` iff
`kind in {unbounded, not_applicable}`. `declared_zero(reason)` records a
zero bound with its reason. `total()` orders kinds `bound < measured <
estimate` and returns the weakest kind present.

`ErrorBudget` splits the componentwise channel envelope `E^ch` of
`sec: frequency order` into typed terms. The slots and the names `E_num`,
`E_phys` and `E_tail` are `[extension]`. Slots, in order:

| slot | content | budget symbol |
|---|---|---|
| `basis_remainder` | `[extension]` truncation bound of `eq: channel residual average` from `RemainderInputs` (angular residual and order-`N+1` derivative envelopes times absolute moments; for a capped truncation the lower-set margin sum of Section 8.1); `unbounded` for a line-kernel basis with channel smoothness `< N + 1`, and in `predict(samples=...)` when order `N + 1` is not in `certified_orders`; on a screen route `P` is the intrinsic residual only | `[extension]` `N_src <rho_nu>` |
| `statistical_input` | `A sum_a \|S~_a\| Delta_a`; an explicit `Delta` and a moment-level discrepancy not attributed to an assumption are summed (weaker kind) | `[extension]` `N_src sum_a \|S_a\| Delta_a` |
| `physical_kernel` | kernel model discrepancy; `unbounded` unless declared | `E_phys` |
| `harmonic_truncation` | omitted harmonics beyond `m_max`; the zero `bound` is conditional on the population lying inside the `Support`; `predict(samples=..., kernel=...)` and `direct_channel_average` check concrete samples (Section 6.1), a basis-level zero without samples keeps the unchecked hypothesis in its note | part of `E_num` |
| `excluded_tail` | population outside the declared support; in `predict(samples=...)` and `direct_channel_average` a `Support.truncated=False` declaration contradicted by concrete samples outside `gamma`, `B` or depth is `unbounded` (traced samples are not checked and the declared zero is kept) | `E_tail` |
| `numerical` | per-column envelope `\|C' - C\|` `(4 n_ch, n_real)` of the primary route refined against itself (2x angular nodes; `convergence="full"` also 2x Bessel or `F`/`G` resolution), contracted with `\|m\|` by `predict` (invariant under `Reference.scales`); continuum `F`/`G` tail bound on the mass column; kind `estimate` | `E_num` |
| `screen_exponent` | Taylor route `not_applicable`; Gaussian, empirical, Laplace and Gamma screens a zero `bound`; cumulant screen `unbounded` without `g5_bound`, otherwise the `estimate` `A <H_I>_angles max\|w_0\| (e^{eps5,j} - 1)` at the reference point (basis) or `A <\|P_j\|> (e^{eps5,j} - 1)` with the phased-sum modulus (direct average), `eps5,j = tau_max^5 g5/5!` at the channel's lower edge | `R_5 bound of eq: independent gaussian screen` |
| `depth_model` | `tau <\|K_P\| \|delta varphi\|>` via `depth_error_bound` (`estimate` by default) | `N_src tau <\|K_P\| \|delta varphi\|>` (`[extension]` depth perturbation; a `depth_error_bound` term carries `E_phys`) |
| `amplitude` | `delta N_src (\|C m\| + e)`, `e` the valued per-electron slots (`depth_model / N_src` and Stokes-unit assumption allowances `/ N_src` included; `excluded_tail` not rescaled), the same in `predict` and `direct_channel_average`; a concrete `delta N_src = 0` is a zero `bound` ("amplitude declared exact"); a traced one keeps the weakest kind of `bound` and the valued slots; a negative or NaN value raises through `equinox.error_if`, a complex one `ValueError`; `None` is `unbounded`; an `ErrorTerm` input is taken as the whole slot | |
| `assumption` | tuple of `(name, ErrorTerm)` pairs, one per declared assumption; an `assumption_allowances` entry replaces the named term (Section 7.3) | `E_phys` |

`terms()`, `total()`, `unbounded()`, `envelope()` and `to_dict()` are
provided; `to_dict()` fills the `manuscript_term` of each slot. A budget with
assumptions crosses a JIT boundary through `equinox.filter_jit` (the names
are string leaves).

`Provenance` is a frozen dataclass of hashables (`package_version`, `kernel`,
`channels`, `truncation` (including `max_orders`), `reference`, `support`, `phase_route`,
`quadrature`, `assumptions`, `units`, `numerics`, `certified_orders`,
`finite_checks`, `notes`) with `to_dict()`, `with_notes()` and
`with_assumptions()`. `certified_orders` keeps its name for API
compatibility; it lists the derivative orders validated by finite-difference
tests (finite checks, not certificates). Notes such as "incident polarisation not modelled" and
"observing response assumed exact" are added when applicable.

`Prediction(stokes (n_ch, 4), amplitude, moments, budget, provenance,
channels)` offers `to_dict()`, `summary()` and
`propagate(R, response_uncertainty=None) -> ErrorTerm (n_data,)`, which
returns `|R| @ envelope + |delta R| @ (|stokes| + envelope)`
(`sec: frequency order`; the response-error term is stated after
`eq: chromatic beam response`); the second term is `unbounded` when
`delta R` is not supplied. `response_uncertainty` may be an `ErrorTerm`
(for example `BandpassFit.response_uncertainty()`): the result has the
weaker of the two kinds, and a term without a value (`unbounded` or
`not_applicable`) makes it unbounded.

`RemainderInputs(rho_ang, H, absolute_moments, depth_tail,
intrinsic_residual, kind, *, absolute_depth_coefficients=None,
margin_H=None, margin_moments=None)` collects the inputs of the
`[extension]` truncation bound
`<rho_ang> + sum_lk H_lk <|P_l P_k| ||z||^{N+1}>/(N+1)!` of the residual in
`eq: channel residual average` (`epsilon_{X,j}` of `eq: XV joint response`
for `I, V`), with `rho_ang` bounding the angular remainder of
`eq: angular channel remainder`; `depth_tail` and `intrinsic_residual` are
the inputs of the `[extension]` depth-Taylor bound (depth-degree layout).
`from_samples(samples, basis, *, kernel=None, derivative_envelope="probe",
angular_residual=None, phase=None, ...)` estimates the order-`N+1`
envelopes on the samples (`kind="estimate"`) and computes the absolute
moments on the samples it is given, so those samples must be the predicted
population (or its absolute moments must be recomputed there, as README
example (a) does).
`phase=None` means `basis.phase`, so the probe describes the route the basis
uses (a basis without a `phase` field falls back to the exact per-emitter
phase); another route makes the probed `P` inputs describe that route. The
`"probe"` envelope is refused (`ValueError`) unless `N + 1` is in
`SpectralBasis.certified_orders` (0..3 on the harmonic kernel, so
`N <= 2`); a supplied `derivative_envelope` array runs no `jacfwd` and is
not refused. `predict(samples=..., kernel=...)` does not raise there: it
leaves `basis_remainder` `unbounded` and its note names the order and
points to `errors=RemainderInputs(...)` or
`from_samples(..., derivative_envelope=<array>)`. `basis_remainder` returns
`unbounded` itself for a line-kernel basis with channel smoothness
`< N + 1`. In the `[extension]` depth-degree layout on a Taylor route the
depth term uses `absolute_depth_coefficients` `(n_ch, n_a)` =
`sum_m |c_{a,m} R_j(nu_m)|` when supplied (kind of the inputs) and
otherwise the modulus of the phased `b = 0` coefficient (kind `estimate`).
On a screen route `P` is `intrinsic_residual` with no depth-Taylor term; the
emitter-depth/screen mismatch belongs to the `independent_screen`
assumption term.

The probe differentiates in `z_3 = (z_gamma, z_B, z_depth)` by one of two
methods (`_remainder_probe.probe_method`). For a kernel with
`angular_taylor` and `derivatives="analytic"` (the default
`HarmonicKernel`) it takes the `(z_gamma, z_B)` partials from
`angular_taylor` at each probe point, one pass per depth order `b` with the
single phase weight `d^b_{z_depth} exp(i tau (depth + s_depth z_depth)) =
exp(i tau depth) (i tau s_depth)^b`; the norm is the symmetric Frobenius
norm `sqrt(sum_beta |beta|!/beta! |d^beta|^2)`. Otherwise it nests
`jax.jacfwd` of `angular_projection` (the 0.2.0 algorithm, on the chunked
0.3.0 kernel). The two agree to 1e-12
relative per channel and Stokes block (`test_probe_taylor.py`). Costs at
the benchmark (`L = 8`, `N = 2`, probe order 3; JAX 0.10.0 / 0.10.2):

| probe | peak RSS | time per probe point |
|---|---|---|
| 0.2.0 (nested `jacfwd`) | 70.7 to 72.2 GB / not measured | 123 to 159 s including compile, two-point runs / not measured |
| 0.3.0 `angular_taylor` (default) | 3.2 / 3.7 GB | 6.7 / 7.2 s per further point; 13.2 s including compile |
| 0.3.0 nested `jacfwd`, `derivatives="analytic"` (`method="jacfwd"`), budget not divided (default) | 2.15 / 2.02 GB | 22.8 / 21.9 s per further point |
| same, `for_tangents(4^q)` (earlier 0.3.0 state) | 1.68 / 1.77 GB | 46 / 43 s per further point; 53 / 55 s including compile |
| 0.3.0 nested `jacfwd`, `derivatives="autodiff"`, `for_tangents(4^q)` (default) | 1.96 / 2.89 GB | 178 / 206 s for one sample point including compile |
| same, budget not divided | 3.97 / 10.09 GB | 103 / 124 s for one sample point including compile |

The nested-`jacfwd` probe carries the primal and three tangents per level,
so an order-`q` nesting holds `4^q` copies of the projection's working
set. It runs the projection with
`kernel.for_tangents(tangent_divisor(kernel, q))`: `4^q`
(`chunk_budget // 64` at `q = 3`) for `ContinuumKernel`,
`HarmonicKernel(derivatives="autodiff")` and unknown kernels, and 1 for the
analytic `HarmonicKernel`, whose tangents do not pass through the Bessel
quadrature. On the analytic kernel the division lowered the peak by 12 to
24 % and made the probe 1.8 to 2.5 times slower; divisors 4 and 16 were
also slower than 1 (32.5 and 34.4 s per further point with JAX 0.10.0).
On the `"autodiff"` kernel the undivided probe needs 10.1 GB with JAX
0.10.2, so it keeps `4^q` and is about 1.7 times slower than undivided
(divisor 4: 121 s and 5.3 GB with JAX 0.10.2, 121 s and 2.4 GB with JAX
0.10.0). On the continuum kernel of README example (b) the undivided
probe held 1.85 / 5.0 GB and divisor 4 held 1.26 / 2.18 GB, against
1.15 / 1.80 GB at `4^q` (Section 6.2). All divisors give the same `H` to
3.3e-15 relative per block, and divisor 1 is bit-identical to the analytic
default. The margin envelope builds one nesting per margin order that
occurs. `angular_residual` caps its sample batch by the kernel's
`samples_per_step` and projects with `for_tangents(batch)`. The
`angular_taylor` row and the `4^q` analytic row are serial runs on an
otherwise idle machine (one and three samples plus the reference point);
the other rows are serial runs at load averages 9 to 30 from concurrent
jobs, so their times are noisy. The analytic undivided row repeats an
earlier measurement (2.2 / 2.0 GB, 25.5 / 17.3 s) that this table had
attributed to `derivatives="autodiff"`.

### 8.1 Lower-set remainder for capped truncations `[extension]`

For a capped truncation the retained multi-indices form a lower set
`Lambda` and the total-degree operator-norm form does not apply. The
remainder of `T_Lambda f = sum_{beta in Lambda} d^beta f(0) z^beta / beta!`
is bounded by a sum over the telescoped margin `S(Lambda)`
(`lower_set_margin`):

```
|f(z) - T_Lambda f(z)| <= sum_{beta in S} |z^beta| / beta! sup_{t in [0,1]} |d^beta f(p_k(t))|
p_k(t) = (z_1, ..., z_{k-1}, t z_k, 0, ..., 0),  k the first nonzero coordinate of beta
```

for `f` of class `C^{|beta|}` on the box spanned by `0` and `z`. Derivation,
by induction on the dimension `d`: write `Lambda = union_{j <= J}
Lambda_j x {j}` over the last coordinate (each section `Lambda_j` is a
lower set). The one-dimensional Taylor step in `z_d` at fixed `z'` gives
`f = sum_{j <= J} z_d^j / j! h_j(z') + R_d` with `h_j = d_d^j f(., 0)` and
`|R_d| <= |z_d|^{J+1} / (J+1)! sup_t |d_d^{J+1} f(z', t z_d)|` (integral
form, valid for complex `f`). Since `T_Lambda f = sum_j z_d^j / j!
T_{Lambda_j} h_j`, the difference is `R_d + sum_j z_d^j / j! (h_j -
T_{Lambda_j} h_j)`, and the induction hypothesis applied to each `h_j`
telescopes the rest. Hence `S = {(0, ..., 0, J+1)} union_j S(Lambda_j) x {j}`
with `S({0..n}) = {n+1}` in one dimension. The path `p_k(t)` lies in the box,
so the supremum over the box also bounds.

* For total degree `|beta| <= N`, `S` is the shell `|beta| = N + 1`, the
  multi-index form of the order-`N+1` Taylor remainder of
  `eq: channel basis expansion`; uncapped truncations keep the `[extension]`
  operator-norm form as the default.
* `S` contains every minimal element of the complement of `Lambda` and can
  contain more. The minimal elements alone do not bound the remainder:
  for `Lambda = {0,1}^2` (for example `Truncation(., ., 2,
  max_orders=(1, 1, None))` in `(z_gamma, z_B)`) and
  `f = (x - x^2)(y - y^2)` at `(1, 1)`, the remainder is 1, while the sum
  over the minimal elements `(2,0)` and `(0,2)` with the box supremum is
  0.5. `S` adds `(2,1)`, whose term covers it
  (`test_minimal_elements_alone_do_not_bound_a_tensor_product_set`).
* Every `beta` in `S` has a predecessor `beta - e_i` in `Lambda`, and
  `|beta| <= N + 1`.

`basis_remainder` of a capped basis is `rho + sum_lk sum_{beta in S}
margin_H margin_moments / beta!` per channel and component, with
`margin_H` `(n_ch, 3, n_lk, n_m)` the path supremum of `|d^beta K_{X;lk}|`
over the `n_m` rows of `truncation.margin_rows()` and `margin_moments`
`(n_lk, n_m)` the absolute moments `<|P_l P_k| |z^beta|>`. The operator-norm
inputs `H`, `absolute_moments` alone leave it `unbounded` with a note naming
the missing inputs. `from_samples` fills `margin_H` from the path points
`p_k(t)`, `t in {0} union segment_points` (an `estimate`; every order
`|beta|` must be in `certified_orders`), `margin_moments` and, in the
`[extension]` depth-degree layout, the margin `intrinsic_residual`, whose `P`
entries are the `(z_gamma, z_B)` derivatives at the emitter depth. A
supplied `derivative_envelope` then has shape `(n_ch, 3, n_lk, n_m)`. The
numerical checks (`test_lower_set_truncation.py`,
`test_lower_set_remainder.py`): the remainder of a polynomial in `Lambda`
and its bound are zero; monomials on the margin attain the bound (relative
1e-13) for minimal elements and are covered otherwise; non-separable test
functions `exp((a + ib).z)` and `1/(1 - c.z)` are covered at random points
with a worst remainder/bound ratio above 1e-3; and `|predict - direct| <=
basis_remainder` holds for capped harmonic-kernel bases in both index
layouts, with a finite error above 1e-3 of the scale.

## 9. Basis and prediction (`basis.py`, `predict.py`)

`build_basis(kernel, channels, truncation, reference, *, support, phase=None,
quadrature=None, allow_truncated=False, convergence="angular", E_phys=None,
allow_nonsmooth=False, cross_route=None)` is an eager Python function
(validation on concrete inputs, provenance, the `required_m_max` refusal)
around a jitted core; `jax.jacfwd` with respect to the reference applies to
the core. `SpectralBasis` stores `I_basis (n_ch, n0)`, `V_basis (n_ch, n0)`,
`P_basis (n_ch, n2)` complex, `kernel_terms` (the kernel's four error
slots), `provenance`, `certified_orders` (set to `(0, 1, 2, 3)` by
`build_basis`; the name is kept for API compatibility: these are the
derivative orders validated by finite-difference tests, finite checks, not
certificates) and `phase`; `response_matrix()` returns `C (4 n_ch, n_real)`.
For a Dirac-line kernel a channel `smoothness < N + 1` is refused unless
`allow_nonsmooth=True` (the derivative columns then miss the edge
contributions of the moving lines, and `basis_remainder` is `unbounded`).

`convergence="angular"` (default) does one extra build: the same route at
doubled angular nodes (harmonic) or doubled `n_nu` and `n_eta` (continuum),
which fills `numerical` with the per-column envelope `|C' - C|`. `"full"`
also doubles the Bessel or `F`/`G` resolution; `False` leaves `numerical`
unbounded. The product-versus-tensor route check of the harmonic kernel is
opt-in: `cross_route=None` runs it only for `convergence="full"`, and
`True` or `False` decides explicitly (`ValueError` for a non-bool value or
for `cross_route=True` with `convergence=False`). When it runs, one more
build on the other angular route records
`max_a max_j |dC_ja| / max_j |C_ja|` as a named `route check` in
`provenance.finite_checks` (not a budget term; a large ratio can reflect
the tensor route's own error on derivative columns), and the `numerical`
term is unchanged. A column that is zero in the basis and nonzero in the
other route gives the ratio `inf`. `provenance.quadrature` names the
`numerical_route` and the `check_route` (`None` when the check did not
run). On the tensor route
`build_basis` refuses a channel that no node line reaches and notes one
narrower than `4/min(n_mu, n_eta)` in `(nu_hi - nu_lo)/centre` (Section
6.1). The route check and the `numerical` note name such channels when
the rebuild is on the tensor route.
`basis_convergence(basis, kernel, *, factor=2, full=False,
cross_route=False)` computes the envelope directly.

`predict(basis, moments, *, amplitude, errors=None, statistical_input=None,
amplitude_uncertainty=None, excluded_tail=None, depth_model=None,
samples=None, kernel=None, assumption_allowances=None) -> Prediction`
contracts `C m` and assembles the budget; per-electron slots are computed
at unit amplitude and scaled by it. Every missing input is an `unbounded`
slot: `basis_remainder` needs `errors` (a `RemainderInputs`, or `samples`
together with `kernel` for a probe), `statistical_input` needs `Delta_a` as
an `(n_real,)` array, a scalar (broadcast to every moment; `0` declares
exact moments) or an `ErrorTerm` over `m`, unless an unattributed
moment-level discrepancy is present (the two are summed), `depth_model` and
`amplitude` need their inputs, and `excluded_tail` follows
`Support.truncated`. With `amplitude = 0`, `amplitude_uncertainty > 0` and a
valued `depth_model` the amplitude slot raises through `equinox.error_if`.
`assumption_allowances` replaces named assumption terms (Section 7.3).

With `samples` and `kernel`, `predict` (i) probes `RemainderInputs` with
`from_samples(samples, basis, kernel=kernel, angular_residual="probe")` on
the basis phase route when `errors` is not given, and leaves
`basis_remainder` `unbounded` with the reason when `N + 1` is not in
`basis.certified_orders` (for example `N = 3`: pass
`errors=RemainderInputs(...)` with a supplied `derivative_envelope`);
(ii) always replaces `harmonic_truncation` by
`kernel.truncation_error(basis.support, basis.channels, samples=samples,
reference=basis.reference, phase=basis.phase)`, so the Support check runs;
(iii) makes a declared-complete `excluded_tail` `unbounded` when an emitting
sample lies outside the Support. `errors` that is not a `RemainderInputs`
raises `ValueError`.

`direct_channel_average(samples, kernel, channels, *, amplitude,
reference=None, phase=None, support=None, excluded_tail=None,
amplitude_uncertainty=None, depth_model=None, batch_size=256,
pitch_density=None, assumption_allowances=None)` averages the channel kernels over a discrete
population without truncation (`basis_remainder = not_applicable`,
`numerical` `unbounded`); it checks the samples against the `Support` for
`harmonic_truncation` and `excluded_tail`, and its amplitude slot has the
same cross term as `predict` (`delta N_src` times the valued per-electron
slots, `depth_model / N_src` and the screen term); the omitted unbounded
`numerical` slot is named in the note. With `ContinuumKernel(pitch="joint")`,
`samples` represents the marginal over the five remaining coordinates.
`pitch_density` supplies the density per unit pitch cosine at each viewing
cosine, conditioned on those coordinates. A scalar applies to every sample.
Each channel contribution is multiplied by twice its density. The original
sample weights set the normalization.

## 10. Fit module (`fit/`)

`StokesData(stokes, noise, mask=None, response=None, discrepancy=None,
response_uncertainty=None)`: `stokes (n_ch, 4)` channel-major, or the data
vector `(n_data,)` with a `response (n_data, 4 n_ch)`; `noise` is `(n_data,)`
variances or an `(n_data, n_data)` covariance; `mask` marks kept rows and
broadcasts from `(4,)` to `(n_ch, 4)` (with a response, a mask over the
`n_data` rows). `whitened()` returns `(L^-1 d, L^-1)` on the kept rows with
`Sigma_kept = L L^T`; `design(C)` returns `R C` on the kept rows;
`dof(n_params) = n_kept - n_params`; `discrepancy_vector()` propagates a
Stokes-space `ErrorTerm` by `|R|`.

`fit_linear(basis, data, parameter_map=None, *, assumptions=None,
amplitude="fit", discrepancy_policy="bias_bound", tol=1e-8,
diagnostics=True) -> FitResult` (exactly one of `parameter_map` and
`assumptions=`, Section 7.6): with `m = P theta + c` and
the unknown `u = (A, A theta)`, the design is `G = R C [c | P]`; the solver
minimises `||L^-1 (d - G u)||` by a rank-revealing SVD of the
column-equilibrated design `G D`, `D = diag(1/||G_i||)`, so the rank does
not depend on the `Reference` scales (minimum equilibrated-norm solution
when rank-deficient); `A = u[0]`, `theta = u[1:]/u[0]`; Fisher
`G^T Sigma^-1 G`, covariance `D V s^-2 V^T D` from the SVD of the whitened
`G D` (equal to `(G^T Sigma^-1 G)^-1` at full rank; `None` when
rank-deficient, rank reported).
`bias_bound = |K| (|R| E + |delta R| (|S_hat| + E))` with
`K = (G^T Sigma^-1 G)^+ G^T Sigma^-1`, `E` the declared discrepancy and
`S_hat` the fitted channel Stokes (`eq: estimator bias`, with the
channel-envelope term `|R| E` of `sec: frequency order` and the
response-error term stated after `eq: chromatic beam response`). It
has the discrepancy's kind, or `estimate` when the plug-in
`|delta R| |S_hat|` term is nonzero. It is `unbounded` when no valued
discrepancy is declared, when a `response` is set without
`response_uncertainty` (zeros declare `R` exact), and when the design rank is
below `n` (only the identified projection is bounded; its maximum is quoted
in the note). The prediction's `statistical_input` is the one-sigma noise
plus `|dm/du| bias_bound` (kind `estimate`; exact in `m` for a fixed
amplitude, linearised through `theta = u[1:]/u[0]` otherwise) and is
`unbounded` whenever `bias_bound` is, including the default fit without a
declared discrepancy. `"inflate"` adds `diag(delta^2)` (declared discrepancy
only) to `Sigma` and is labelled a heuristic: the Fisher matrix, covariance,
`chi2` and the identifiability report then describe the inflated weights;
a provenance note gives the `chi2` under the declared noise.

Nonlinear: `Parameters(log_amplitude, tables, hyper, logits)`, `Transform`
(`forward`, `inverse`, `log_det`: log for amplitude and sigma, softmax for
nodal weights, tanh-box for support intervals), `LogDensity(basis, data,
parameter_map=None, prior=None, transform=None, *, amplitude=None,
assumptions=None)` callable in `z` (jit, grad, vmap; exactly one of
`parameter_map` and `assumptions=`, Section 7.6),
`fit_bfgs(logdensity, z0, *, maxiter=500, tol=1e-9, precondition=True,
restarts=2, line_search_maxiter=30, diagnostics=True)` (refuses
`n_params > 2000`; the search runs in Gauss-Newton-diagonal scaled
coordinates with the curvature floored at 1e-6 of the largest diagonal
entry, so the scale ratio is at most 1e3, and restarts after a line-search
failure; a trial point with a non-finite density or a log slot beyond
`|z| = 700` gets objective `+inf`; after a run that did not succeed the
lowest finite objective among the returned point, the recovered pre-step
point and the start is kept), `fit_nodal(basis,
data, nodes, *, iters=500, step=0.1, discretisation=None, tol=1e-8,
diagnostics=True)` (exponentiated-gradient steps on the simplex with the
amplitude profiled; the weights are the nonnegative witness of
`sec: linear fit`, with nodes in all six variables `[extension]`, and
`discretisation` is the caller's `[extension]` envelope of the node
discretisation, entering as a supplied channel envelope,
`sec: frequency order`). Both return a `FitResult`; its `converged` flag is
the optimiser's own (BFGS success or the float64 precision floor; the nodal
simplex stationarity residual), not a global-optimum statement.

`fit_bfgs` forms `bias_bound = |K| |delta|` over `z` with
`K = J^+ L^-1`, `J` the Jacobian of the whitened model at the optimum (the
Fisher covariance at full rank; an equilibrated pseudo-inverse otherwise,
used only for the quoted maximum). `delta` and the `unbounded` cases are
those of `fit_linear`: no valued discrepancy, a response without
`response_uncertainty`, or rank below `n`. A valued result is an `estimate`
whose note begins "linearised at the optimum (Gauss-Newton ...; prior and
log-Jacobian curvature excluded)"; the linearisation error is not bounded,
and with an informative prior the MAP response to `delta` is smaller than
`|J^+ L^-1| delta`. The prediction's `statistical_input` is the one-sigma
noise plus `|dm/dz| bias_bound` (`estimate`) when a discrepancy is
declared, and `unbounded` otherwise (the noise maximum is quoted in the
note), as for `fit_linear`. `fit_nodal` has `bias_bound = None` and an
`unbounded` `statistical_input` with or without a discrepancy: the softmax
gauge makes its Fisher matrix in `(log A, logits)` singular, so no
covariance is formed. The same data therefore give the same error kind on
the linear and BFGS routes. From the degenerate start `z0 = 0` on
`gaussian_screen(fit_hyper=True)` BFGS returns but ends away from the truth;
start from a projected or near-truth point.

Diagnostics: `identifiability(basis, data, parameter_map, *, tol=1e-8,
theta=None, reference=None, amplitude=True)` gives the SVD of the whitened,
column-equilibrated design `G D` (the same rank rule as `fit_linear` and
the BFGS/nodal Fisher summaries), a labelled null-space basis,
per-parameter resolution and `weak(threshold)`. Singular values, modes,
`null_basis` and resolution are in the scale-invariant equilibrated
coordinates; `column_scales` holds `D`, and `D @ null_basis` gives the null
directions in `u`. `feasibility_checks(moments, index,
support)` tests necessary conditions only for `m` to be the moments of one
nonnegative, normalised distribution on the declared support
(`sec: finite joint response`):
`m[0] = 1`; PSD of the `(z_gamma, z_B)` block of `M0_{00}`; support bounds;
`|M2_{00;000}| <= 1`; `|M2_{00;2s0}| <= M0_{00;2s0}` and the `z_B^2`
analogue; `|<P_1^2 e^{2i phi}>| <= <P_1^2>`; Cauchy-Schwarz
`|M2_{00;100}|^2 <= M0_{00;200}`, `|M2_{00;010}|^2 <= M0_{00;020}`. Checks
that need `M0` with `b > 0` are listed as not computable from the fitted
vector. `FitResult` carries `theta, moments, amplitude, fisher, covariance,
rank, chi2, dof, converged, n_iter, bias_bound, identifiability,
feasibility, prediction, provenance` and `to_dict()`, which emits strict
JSON (non-finite floats become `null`, so the `NaN` placeholders of a
fitted-hyper record round-trip; the `to_dict()` of `Prediction`,
`JointMoments`, `Provenance` and `AssumptionRecord` share the same
rendering). For a map with `free_hyper` the provenance of the result and of
its prediction carries the note "fitted hyper-parameters of '<map>' (the AssumptionRecord
holds NaN placeholders for them): hyper:<closure>:<name>=<value>, ...".

### 10.1 Response reduction and identifiable combinations `[extension]` (T-006)

Modules `fit/layout.py`, `fit/reduction.py` and `fit/combinations.py`, with
the result types in `fit/combination_result.py` and private helpers in
`fit/_relations.py`, `fit/_combination_core.py`,
`fit/_combination_errors.py`, `fit/_combination_json.py` and
`fit/_discrepancy.py`. The code is eager NumPy on concrete values and is not
`jax.jit` safe. `fit_linear`, `fisher` and `identifiability` keep all their
defaults.

**Coordinates.** `CoefficientLayout.build(index, reference, *,
components=None, include_ext=True)` appends the `len(index.h0_ext)` real
`M0` rows with `b >= 1` to the `n_real` slots of `m`, giving the full
coordinates `a = A (m, m0_ext)` with `A = N_src/N_*` (60 = 52 + 8 in the
`[extension]` continuum SED example, the worked example below). Structural
zeros are the extension slots and any row whose basis vanishes by
`eq: angular parity`. `pad(C)`, `full_vector(moments, amplitude=1.0)`,
`raw_scales` and `to_raw(a)` convert between the layouts.
`coefficient_bounds(layout, support, *, amplitude_bound)` returns the `bound`
`|a_j| <= A_max z_g^r z_B^s z_d^b`, with `z_v` the largest scaled distance of
the declared `Support` from the reference. It holds for electrons inside the
support only; both declarations belong to the caller.

**Reduction.** `reduce_response(basis, *, relations="auto", declared=(),
representatives="gamma", include_ext=True, check_rtol=1e-10)` takes no data,
noise or moments. It returns a `ResponseReduction` with `C = H T`, `H =
C[:, representatives]`, `q = T a`, the Euclidean factorisation `T = L Q`
(`Q Q^T = I`, `L L^T = T T^T`, from `numpy.linalg.qr(T.T)`, or a thin SVD
when row-rank deficient), `delta_C = C - H T`, `null_basis`, labels,
formulas, the applied relations with their residuals, and `notes`. Relation
sources are kept apart in `LinearRelation(weights, source, scope)`:

* `structural`: identically zero columns, checked to be exactly zero.
* `analytic`: the continuum scaling identity. `ContinuumKernel` computes
  `K = B Phi(B gamma^2)`, so `K(gamma/sqrt(lambda), lambda B) = lambda K`
  and `B dK/dB - (gamma/2) dK/dgamma - K = 0`. In the `z` coefficients this
  reads `(s+1)/eps_B c[r,s+1] - (r+1)/(2 eps_g) c[r+1,s] - (1 + r/2 - s)
  c[r,s] = 0` with `eps_g = s_gamma/gamma0` and `eps_B = s_B/B0`, in every
  block `(h, part, l, k, b)`, for any `Truncation` accepted by `build_basis`,
  any channels, any `PhaseWeights` and any positive scales. At 20 %/20 %
  scales it gives the four identities of the `[extension]` continuum SED
  example; the general identity is the differential form of
  `eq: field scaling`. Uncapped blocks of degree `D` keep `D + 1` groups,
  and the set is complete there (the `D`-jet of `B Phi(B gamma^2)` is fixed
  by `D + 1` numbers). Capped blocks are checked on listed cases by a
  jet-rank oracle.
* `declared`: a caller statement with a scope, checked to `check_rtol` and
  then treated as exact.
* `approximate`: kept with `delta_C`. `find_column_relations(reduction_or_basis,
  *, rtol=1e-10)` proposes zero, identical and proportional columns from the
  sampled grid, only with this source.

`relations="auto"` applies the continuum relations only when the basis
provenance names the `continuum` kernel; for `HarmonicKernel`,
`PolynomialTestKernel` and unnamed kernels it keeps structural zeros only and
records why in `notes`. `relations="continuum"` raises `ValueError` for them,
and `relations="none"` gives the ungrouped comparison. `representatives` is
`"gamma"` (the `s = 0` columns) or a tuple of `(r, s, b)` most preferred first;
`MANUSCRIPT_REPRESENTATIVES` of the example reproduces the `T` of the
2026-09-26 draft.
The choice changes only `H`, `T` and the labels. The relative residual of a
relation is `||C w||_inf / sum_j |w_j| ||C_j||_inf`. For an exact reduction
`max|C - H T| / max|C|` must stay within the residual limit propagated
through the elimination (`check_rtol` times `max_d sum_i ||R_i||_1
|R_D^-1|_{d i}`). This check uses a finite float64 tolerance and does not
certify the relations.

**Fit.** `fit_combinations(basis, data, *, max_sigma, reduction=None,
parameter_map=None, assumptions=None, amplitude="fit", metric=None, rank_tol=1e-8,
cluster_rtol=1e-10, discrepancy_policy="bias_bound", coefficient_bound=None)
-> CombinationFit` fits the reduced model `R H T a` in unknowns `x` with
`a = a_off + J x`:

| Case | `x` | `J` | `a_off` |
|---|---|---|---|
| no map, `amplitude="fit"` (default) | `a` | `I` | 0 |
| no map, fixed `A` | `a[1:]` | `I[:, 1:]` | `A e_0` |
| affine map, `"fit"` | `(A, A theta)` | `[[c, P]; 0]` | 0 |
| affine map, fixed `A` | `A theta` | `[[P]; 0]` | `A [c; 0]` |

`metric` is `None` (Euclidean in `a`), positive weights `(n_full,)` or an SPD
matrix. It is pulled back to `M_x = J^T M J = R_x^T R_x`. The fit factors
`T J R_x^-1 = L Q` and decomposes the whitened `G_w = L_Sigma^-1 R H L` by
SVD. An SVD of `H` alone would change the metric (a test checks that it
changes the singular values by more than 1 %). The numerical rank counts
`s > rank_tol s_max` (strict; a cluster that straddles the cutoff is decided
by its minimum and noted); a mode is retained when `s >= 1/max_sigma`
(inclusive) and it is numerically nonzero. `max_sigma` is required and may be
`math.inf`. Runs of singular values with gaps `<= cluster_rtol s_max` form
clusters, which are classified as a whole by their minimum and receive a
canonical basis from the observation (pivoted Gram-Schmidt on the cluster
projector in the metric coordinates). The gap is absolute (relative to
`s_max`) because a computed singular vector is determined only to about
`u s_max / gap`. Pivot norms within `max(1e-8, 1e3 u s_max / sep)` of the
largest count as tied and the lowest index wins (`sep` is the distance of the
cluster to the rest of the spectrum), so two LAPACK builds that tie a
symmetric pair to 1e-11 choose the same basis; the basis is a convention and
only the cluster subspace is meaningful. Signs make the largest component of
each direction in `x` positive. For the retained modes `W = R_x^-1 Q^T V_R`
and `B = V_R^T Q R_x` (`beta = B x`, `B W = I`). With `V_R = V_svd O` (`O`
block-orthogonal, `+-1` outside clusters) and the SVD's own left vectors
`U_R`, `K_beta = O^T D^-1 U_R^T L_Sigma^-1`, `K = W K_beta`, `x_hat = W
beta_hat`, `Pi = W B` and `Cov_x = W O^T D^-2 O W^T`, so `K`, `Pi` and
`Cov_x` do not depend on the cluster basis and `K C = Pi` holds to `O(u
cond)` (`tests/model/test_combinations_accuracy.py`; rebuilding `U_R = G_w V_R
D^-1` would give `O(u cond^2)`, 1.2e-3 at `max_sigma = inf` on a
12-channel continuum case). `beta_sigma` is the square root of the diagonal
of `O^T D^-2 O`: `1/s` outside clusters. Inside a cluster the `beta` are
correlated by at most `(rho^2 - 1)/2`, `rho` the cluster's `s_max/s_min`;
the measured value is noted per cluster. With `max_sigma = inf`, a full-rank affine
map and the same `rank_tol`, `x_hat` equals the `u` of `fit_linear`. When
rank-deficient, the predictions agree if both fits reach the same rank;
`fit_linear` returns the minimum equilibrated-norm solution and this path
the minimum metric-norm solution. The two ranks can differ near `rank_tol`,
because `fit_linear` ranks the column-equilibrated design (28 against 26 on a
16-channel continuum test case).

**Error terms.** With `d = R C a + delta + n`, the estimator satisfies
`x_hat - Pi x = K (delta + R delta_C a) + K n` exactly. The terms are kept
separate:

* `bias = |K| delta` and `beta_bias = |K_beta| delta`, where `delta` is
  composed as in `fit_linear` (`fit/_discrepancy.py`). They bound the bias
  relative to `Pi x`; a reduced rank does not make them unbounded.
* `unresolved = |I - Pi| x_bound` needs a `coefficient_bound` and
  coordinates that select full slots. It is `not_applicable` when `Pi = I`
  (a numerical check) and `unbounded` otherwise, never zero.
* `reduction_bias = |K| (|R| |delta_C| a_bound)_kept` for approximate
  relations with a bound, `unbounded` without one and `not_applicable` for an
  exact reduction.
* The measured bias of a synthetic study comes from
  `CombinationFit.against_truth(a_true, *, discrepancy=None, noise=None)`.

`discrepancy_policy="inflate"` behaves as in `fit_linear`; the singular
values and the retained set then describe the inflated weights.
`CombinationFit.observable(J_obs, *, on="x")` returns the value, `J Cov
J^T`, the gain `J K`, the three error terms, `total()` (unbounded if any term
is) and the sensitivity to the weak and null directions. `slot_status()`
labels each slot `resolved`, `unconstrained` or `mixed` at the threshold
`PI_RTOL = 1e-12` of the `unresolved` check; the per-slot `unresolved` entry
of `to_dict()` is kept for every slot unless `unresolved` is
`not_applicable`. `to_dict()` separates
the claims (`analytic`, `numerical` with `rank_margin`, `practical`) and
lists the limits of Section 12.8.

The representative `a_hat = a_off + J x_hat` has only `n_retained`
independent fitted numbers. It is not a moment vector and is not checked for
feasibility; a zero projection in a null slot is neither a physical zero nor
a bound.

**Worked example.** `scripts/sed_reconstruction_example.py` ports the
`[extension]` continuum SED example (a smooth correlated population in 72
channels over 0.4-3 GHz, from the 2026-09-26 manuscript draft) to these
functions in five steps: the reduction before any data
(`relations="continuum"` with the 2026-09-26 draft's
representatives, which the example defines as `MANUSCRIPT_REPRESENTATIVES`;
the package does not export them), the truth through
`JointMoments.from_samples` and in closed form, mock data from an
independent NumPy/SciPy integration of the full population
(`scripts/sed_reconstruction_direct.py`, which imports only
`syncem.constants`), `fit_combinations(max_sigma=0.1)` grouped,
ungrouped and with an illustrative `coefficient_bounds(amplitude_bound=2.0)`,
and `against_truth` with the direct-minus-forward discrepancy. Each
validation item in its JSON record is labelled a finite check, a measured
value or a statistical check. The plan named three scripts; the example uses
seven (setup, direct, checks, report, summary and figure split out) to keep
files under 400 lines and functions under 50. The guide page
`docs/guide/reconstruction.md` describes the outputs and the results, and
Section 12.12 the acceptance.

## 11. Adapters (`adapters.py`)

`to_joint_faraday(basis, moments)` flattens `a = (l, k, r, s)` and returns
`(coefficients, M, absolute_next)` so that `faraday.joint_faraday_average`
reproduces `predict` for the continuum kernel with delta channels and
`depth_degree = L`. `fixed_harmonic_comparison(basis, expansion, samples)`
compares with `expansion.mixed_average` at the two truncation orders (not an
equality). `burn_screen_check` compares `GaussianScreen` with a delta channel
against `rm.burn_depolarisation`.

## 12. Acceptance summary

The historical acceptance record for `syncem.model` (v0.2.0 through v0.4.0,
including oracle checks, boundary sweeps, test inventory, and known limitations)
is archived in [the `syncem.model` acceptance record](design/model_acceptance.md).
