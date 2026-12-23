# `syncem.model` acceptance record (v0.2 to v0.4)

Historical verification and acceptance summary moved from Section 12 of
[the `syncem.model` design document](../DESIGN.md).

Worktree `synchro-code-review` (JAX 0.10, Equinox 0.13.7, NumPy 2.3, one
CPU machine). The counts below are the tests collected per file by
`PYTHONPATH=. python -m pytest tests/model --co -q`, rechecked against the
0.3.0 collection of 2026-09-25 (Section 12.7 gives the totals and the
`slow` split). Every oracle is
NumPy/SciPy/mpmath code written independently of the JAX path; since 0.3.0
the mpmath values are literals (most generated offline by
`scripts/reference_constants.py`). Two transfer tests added in 0.4.0
recompute their references with mpmath on random slabs and are skipped
without it.
The manuscript's benchmark implementation and saved results are a
verbatim copy in `tests/model/reference` since 0.3.0, so the tests run
without the manuscript repository. Sections 12.1 to 12.9 describe the
0.2.0 acceptance; Section 12.10 records 0.3.0, and Sections 12.11 and
12.12 record 0.4.0.

## 12.1 Benchmark (`tests/model/test_benchmark.py`, 45 tests)

Reproduction of the manuscript's smooth-channel example (Section 5.3.1):
`gamma0 = 20`, `B0 = 1` G, three bump channels at `y_j = 2, 4, 8` with 65 %
half-widths, the correlated population of `population` in
`tests/model/reference/validation/full_response.py` at widths 0.5 and 1.0
(main.tex `sec: finite joint response` describes the width-1.0 case in
words), `HarmonicKernel(m_max=40)` (`required_m_max` is 40, so the
harmonic-tail term is a zero bound), `Truncation(L, L, N)`, pinned against
the saved `finite_IQUV` and `direct_IQUV` rows of the manuscript's
`validation/full_response_results.json`, read from the verbatim copy in
`tests/model/reference/validation` (hash-checked, Section 12.10; units
converted by
`e^2 Omega_0^2 / (2 pi c)`). A fast variant (`L in {2, 4}`, 8 x 8 latent and
64 x 64 angular moment nodes) runs by default; the full variant (`L = 8`,
256 x 256 angular nodes, `N in {0, 1, 2}`) reproduces the table rows,
including the mixed-term deletion change at `N = 2, L = 8`. The basis
itself is checked against the manuscript's finite-difference coefficients
in `test_basis.py::test_benchmark_basis_matches_manuscript_coefficients`
(1e-6 of the largest coefficient per Stokes against the Richardson
combination of the two saved step sizes).

The executed README example (`scripts/model_examples.py a`) prints, for
the full-resolution population (1,048,576 samples) at `N = 2, L = 8`:

| quantity | manuscript | package |
|---|---|---|
| max relative difference from the saved `finite_IQUV` (per channel) | | 1.5e-6, 5.1e-7, 1.4e-6 |
| max relative error against `direct_IQUV` at width 1.0 (per channel) | 1.75e-3 (largest) | 1.75e-3, 5.3e-4, 2.2e-4 |
| `required_m_max` | 40 | 40 |
| harmonic lines meeting a channel at the reference | | `m = 1 .. 26` |
| `independent_screen` declared, measured term vs. reduced-minus-joint shift (of `I`) | | 7.7e-2 covers 7.6e-3 |
| declared inputs plus the remainder probe (`H` and `rho_ang` from a 16-atom discretisation, absolute moments on the population): total kind, envelope (of `I`) | | `estimate`, 3.8e2 (covers the 1.75e-3 error; loose by five orders of magnitude at `L = 8`) |

## 12.2 Oracle checks

| file | tests | establishes |
|---|---|---|
| `test_index.py` | 116 | row enumeration and slots against an `itertools`/`math.comb` oracle over 13 truncations; the worked numbers of Section 3; parity and component masks; hashability and one compile per index |
| `test_errors.py` | 45 | kind arithmetic (`bound < measured < estimate`, `unbounded` propagation), broadcasting, `to_dict` JSON round trips, `Provenance` immutability |
| `test_channels.py` | 41 | every family against closed forms; exact zero at and beyond the support; `jacfwd` finite everywhere; unit-peak and unit-integral areas to 1e-12 |
| `test_channel_compose.py` | 24 | `from_basis` equals `c @` the reference response; `from_basis` columns equal the columns of the same combination integrated directly on the tensor route to 1e-12 (and on the product route for single-reference rows); kernel terms are `\|c\| @` the reference terms; `from_callable` reproduces the `bump` values, derivatives to third order and basis (1e-13); refusal of supports outside `(0, inf)` and of a declared smoothness whose edge derivatives do not vanish; a callable remainder is a `bound` only with a declared `sup\|R^(N+1)\|`; `combine_basis` refuses a reference basis on other callables or tables with the same `describe()`; `fit_bandpass` recovers an exact combination and its covering dominates the residual; `propagate` takes an `ErrorTerm` and reads a valueless one as unbounded |
| `test_channel_compose_boundaries.py` | 10 | boundary of `from_basis` at reference width `w = W (1 + delta)`, `delta` from 0.3 to 0, for `W/c = 0.05` and 0.4: agreement with the direct channel to 1e-12 at `delta = 0`, monotone in `delta`, below 20 times the representation residual; the covering bounds `\|S(R_table) - S(sum c phi)\|` of `direct_channel_average` on a 12-atom population in every Stokes component |
| `test_channel_compose_extremes.py` | 50 (10 `slow`) | the two methods of each composed route compared directly, bypassing the `build_basis` dispatch, at `w/c = 1e-3, 0.3, 0.9` and a support edge at `1e-6 c`, `N = 0, 3` (tensor) and `N = 0, 1` (product; `N = 3` `slow`): `combine_basis` equals a direct `from_callable` build of the same combination to `1e-12` on the tensor route, and for single-reference rows on the product route; a callable bump equals `Channels.bump` (columns to `1e-12`, values bit for bit); `fit_bandpass` on a table in the span of tent references returns the table values (`1e-14` of the peak) and a residual below `1e-13`; `slow`: both product-route methods converge to the same columns (`1e-3` at 128 nodes) |
| `test_tensor_route_blind.py` | 33 (1 `slow`) | the tensor and product routes compared directly through `_build_core`, bypassing the `build_basis` refusal: at `w/c = 1e-3` on 24 x 24 nodes the tensor columns are exactly zero for `N = 0..3` and every product column is nonzero (`N = 3` `slow`); on both sides of the blind half-width `w0` from a NumPy node oracle (`w0 (1 - 1e-6)` zero and refused, `1.05 w0` nonzero, mass error above 0.1 and noted) for 8 x 8, 24 x 24, 64 x 64, 128 x 128, 24 x 48 and 12 x 96 nodes; `w/c = 1e-6` zero and refused and `w/c = 0.9` within 10% of the product route without a note on every grid; the narrow note on both sides of `4/min(n_mu, n_eta)`; the route check of a product basis names the blind 48 x 48 grid; `column_ratio` is `inf` for a zero basis column (also with a NaN delta); the node-line count equals a brute-force NumPy count for four channels on five grids (one odd); the refusal names only the blind channel of two and the reference channels of `Channels.from_basis` (used or with zero coefficients); `ContinuumKernel` is never blind or narrow |
| `test_phase.py` | 20 | Taylor weights, `GaussianScreen` against `rm.burn_depolarisation`, `EmpiricalScreen` against `rm.screen_polarisation`, `CumulantScreen` remainder |
| `test_stokes_nodes.py` | 6 | `stokes_harmonic(n_nodes=)` reproduces the historical output bit for bit at `n_nodes=None` |
| `test_kernels.py`, `test_continuum.py` | 11 + 9 | `PolynomialTestKernel` exactness; `ContinuumKernel` against `ultrarel.F/G` quadrature, mu-independence, `x_min` guard |
| `test_harmonic.py`, `test_harmonic_projection.py` | 20 + 7 | line powers against `scipy.special.jv`; product-coordinate projections against `dblquad` and the manuscript's `full_response_product.projected`; `(gamma, B)` derivatives against Richardson differences to third order; tensor route degrades at narrow channels (recorded) |
| `test_moments.py` | 43 | `from_samples` against explicit NumPy sums on the toy population; `from_vector`, `get`, `to_raw_displacements` |
| `test_bounds.py`, `test_remainder_probe.py` | 15 + 4 | the manuscript bound helpers against closed forms; the probe `H`, absolute moments and angular residual against NumPy oracles on a polynomial kernel; the covering inequality `\|predict - direct\| <= basis_remainder` |
| `test_basis.py`, `test_basis_build.py`, `test_basis_convergence.py` | 5 + 5 + 8 | column algebra exact on the polynomial kernel; benchmark coefficients; refusal rules on both sides (`required_m_max`, smoothness, `L_mu > 0`, phase degree); the per-column `numerical` envelope `(4 n_ch, n_real)` |
| `test_screens.py` | 42 | `LaplaceScreen` and `GammaScreen` weights against SciPy quadrature of the screen densities (Gamma shapes 0.7, 4, 25, both signs); the closed forms of `fig: screen shapes` and the residual position angle `-t + 2 arctan(t/2)` (half the phase of the caption's closed form, plotted in its second row); forced records; the `direct_channel_average` route and the `build_basis`/`predict` route (`depth_degree = 0`) against a per-atom NumPy channel sum to 1e-12, with `screen_exponent` a zero `bound` and the forced assumptions `unbounded` |
| `test_predict.py`, `test_predict_routes.py` | 8 + 3 | `predict` equals `direct_channel_average` and a NumPy oracle to 1e-12 on the polynomial kernel; every budget slot's kind; `propagate`; `filter_jit` and `grad` |
| `test_adapters.py` | 5 | `to_joint_faraday` reproduces `predict` through `faraday.joint_faraday_average` (< 1e-12 with 1e-13-relative-width channels); Burn sign pin; both measured remainders of `fixed_harmonic_comparison` |
| `test_jit_ad.py` | 6 | one trace per static configuration; `grad` with respect to `m0`, closure hyper-parameters and `gamma0` against Richardson differences; `vmap` over a batch of moments |
| `test_docstrings.py` | 115 | every public module of `syncem.model` and `syncem.model.fit` states `LABEL`, units, shapes and what it does not certify; every public class and function has its own docstring, a manuscript label (classes) and a limits statement or a pointer to the module docstring that has one; `docs/DESIGN.md` names every keyword of `predict`, `direct_channel_average`, `build_basis`, `basis_convergence` and the three fit routes, neither this file nor the README repeats a statement superseded by the round-2 fixes, and the README shows `assumption_allowances` with `screen_factorisation_bound` (textual checks only) |

Regression tests of the review fixes (each written to fail before its fix).
The last three files and the fitted-hyper and `cross_route` tests of the
assumption and basis-convergence files are from the second review round:

| file | tests | establishes |
|---|---|---|
| `test_budget_regressions.py` | 8 | basis-forced assumptions stay `unbounded` against a measured zero; records after the first are `unbounded`; the amplitude cross term covers `delta N_src` times the per-electron error; an explicit `statistical_input` adds to an unattributed discrepancy; nonsmooth line-kernel `basis_remainder` is `unbounded`; the per-column `numerical` contraction |
| `test_bounds_regressions.py` | 10 | nonsmooth line bases unbounded inside `RemainderInputs`; per-line `screen_factorisation_bound` covers a two-line channel; the phased depth coefficients give an `estimate` and `absolute_depth_coefficients` a covering `bound`; no depth-Taylor term on screen routes; the probe refused outside `certified_orders` |
| `test_linear_regressions.py` | 13 | `bias_bound` unbounded without `response_uncertainty` and when rank-deficient, responsive to a declared `delta R`; rank and solution invariant under column rescaling from 1e-100 to 1e100; `tol` and the inflated weights reach the identifiability report; the moment bias enters `statistical_input` |
| `test_assumptions_regressions.py` | 14 | `assume()` drops an allowance when another map adds a constraint; a fitted closure's record is a `theta`-independent `"(fitted)"` placeholder (eager, jit, `lax.cond`), so two fits share one pytree structure (`tree_map`, `jnp.stack`, one `filter_jit` trace); non-fitted closures keep their constructor values; the `fully_independent` count formula |
| `test_nonlinear_regressions.py` | 13 | `fit_bfgs` from `z0 = 0` on a fitted Gaussian screen returns a finite point; out-of-domain trial points get `+inf` |
| `test_support_check_regressions.py` | 16 | samples outside the `Support` void the zero harmonic-tail bound (both variables, `1e-9` relative outside and far outside) and a contradicted `truncated=False` tail; samples on the edges and zero-weight samples keep it |
| `test_product_cells_regressions.py` | 7 | derivatives stable across a line/channel-edge coincidence (64 vs 128 nodes; `jacfwd` to second order at `m_max = 40`); both node motions and the dispatcher at `lo/hi` from 2e-6 through the switch 0.1 to 0.5; reverse-mode memory within twice forward mode |
| `test_basis_convergence_regressions.py` | 11 | the `numerical` envelope's shape, invariance under `Reference.scales`, covering of the 64-vs-16-node change, the named route check, the continuum tail on the mass column; the default build does exactly one extra build, the route check runs only on request (`cross_route=True` or `"full"`) and leaves `numerical` bitwise unchanged, `cross_route` validation |
| `test_predict_direct_regressions.py` | 16 | `predict(samples=...)` runs the Support checks of the harmonic tail and of the excluded tail (same kinds as `direct_channel_average` outside the Support, zero bounds inside); `N = 3` leaves `basis_remainder` `unbounded` instead of raising; `assumption_allowances` (a `screen_factorisation_bound` closes a two-ray budget and bounds the error, the same input in `direct_channel_average`, a declared `isotropic_pitch` allowance, three invalid inputs); the direct amplitude cross term; a concrete zero `amplitude_uncertainty` is a zero `bound`, negative values raise (also traced); the sample probe uses `basis.phase` |
| `test_remainder_probe_route.py` | 38 | `from_samples(phase=None)` probes the basis route (harmonic kernel with a Gaussian screen; differs from the per-emitter route; the `predict(samples)` path; a stub basis without `phase` keeps the exact phase); no module, class or method docstring outside the listed modules calls a finite check "certified" (30 modules) |
| `test_nonlinear_bias_regressions.py` | 4 | BFGS and linear fits agree that an undeclared bias is `unbounded`; a declared discrepancy gives the linearised BFGS bias against NumPy `\|pinv(J_fd)\| delta`; when `m` is affine in `z` the bias covers the moment error of data shifted by the discrepancy; nodal `statistical_input` is `unbounded` with or without a discrepancy |

## 12.3 Assumption representation (`test_assumptions.py`, 112 tests; `test_assumptions_jit.py`, 10; `test_predict_assumptions.py`, 3)

Free counts 153, 115, 113, 88, 75, 57, 12 at `(2, 2, 2)`; product
populations reproduce the joint tensor to 1e-13 with `constraint_residual`
zero and measured discrepancy zero; on a correlated 9-atom population with
the harmonic kernel (`m_max = required_m_max = 18`) the reduced prediction
differs from the joint one by more than 1e-3 relative for
`independent_screen` and `field_independent`,
`|predict(m_fac) - predict(m_joint)| <= A |C| Delta` holds to 1e-10 relative,
`|predict(m_fac) - direct| <= assumption + basis_remainder` holds with the
probe `H`, the name appears in `to_dict()`, and without
`discrepancy="measured"` the term and the total are `unbounded`.
`ContinuumKernel(pitch="isotropic")` with `L_mu > 0` raises and the provenance lists
`isotropic_pitch`. `test_assumptions_jit.py` checks `ParameterMap.flatten`
and `unflatten` under plain `jax.jit` for maps with complex (`e^{2i phi}`)
free tables against the eager NumPy layout (regression for a traced
boolean index). In README example (b) the `isotropic_pitch` term is
`unbounded`: the example uses the uniform-pitch closure, its columns vanish
on every `l >= 1` row, and the measured `|m_joint - m_fac|` on the retained
`L_mu = 0` rows is zero by construction, so `predict` does not propagate it
(Section 7.3). A pitch-dependent population is not seen by any measured
term; that dependence stays in the unbounded `physical_kernel` and this
unbounded assumption term, unless the caller supplies an allowance
(README example (d) declares a zero for a population uniform in `mu` by
construction).

## 12.4 Fit

| file | tests | establishes |
|---|---|---|
| `test_observation.py` | 48 | masking, whitening against `numpy.linalg.cholesky`, response handling, discrepancy propagation by `abs(R)`, `dof`, extremes (variances 1e-300..1e300, correlation 0.999999) |
| `test_linear.py`, `test_linear_policies.py` | 8 + 6 | zero-noise recovery to 1e-10 on the full-rank `isotropic_pitch` configuration; `fisher == G^T Sigma^-1 G`; nonlinear Fisher against central differences; 3-sigma coverage over 200 seeds; rank-deficient designs report `covariance is None` and labelled null vectors; `tol` on both sides of a singular value; the bias bound contains the bias of a violating population; `fit_linear == fit_bfgs` to 1e-8 on an affine map |
| `test_nonlinear.py`, `test_nonlinear_fit.py`, `test_nonlinear_boundaries.py` | 16 + 13 + 5 | `Transform` round trips and `log_det`; `grad(LogDensity)` against finite differences; BFGS recovery at zero noise (14 and 50 parameters); the 2000-parameter cap on both sides; nodal recovery of true weights and feasibility at 4100 nodes; logits +/-40 |
| `test_result.py` | 9 | `FitResult` wrapping of BFGS and nodal outcomes with Gauss-Newton Fisher matrices; BFGS `bias_bound` and `statistical_input` `unbounded` without a declared discrepancy; the fitted-hyper provenance note and the `"(fitted)"` closure kind; strict-JSON round trips (NaN placeholders as `null`) with complex tables |
| `test_diagnostics.py`, `test_feasibility.py` | 12 + 9 | singular values against `numpy.linalg.svd` of the whitened design; null vectors leave `A C m` unchanged; crafted infeasible vectors fail exactly the intended necessary condition; margins equal explicit sample sums |
| `test_fit_integration.py`, `test_fit_integration_nonlinear.py` | 9 + 6 | end-to-end synthetic fits on the harmonic kernel (16 channels, `Truncation(1, 1, 1)`, correlated 12-atom population): rank-deficient without `V` data, full rank with all Stokes, recovery within Fisher errors, Gaussian coverage, discrepancy policies with a violating population; `independent_screen` refused by `fit_linear` and fitted by `fit_bfgs`, `field_independent` by BFGS from the projected least-squares solution, `fit_nodal` recovering the atom weights, and the `FitResult` wrappers with the Fisher matrix in `z` and the nodal discretisation term |

## 12.5 Boundary sweeps (`test_boundaries*.py`, 187 tests, 18 of them `slow`)

Collected at 12:36 on 2026-09-24: `test_boundaries.py` 79 (none `slow`),
`test_boundaries_quadrature.py` 14, `test_boundaries_corners.py` 22 (16
`slow`), `test_boundaries_continuum.py` 13 (1 `slow`),
`test_boundaries_depth.py` 40 (1 `slow`), `test_boundaries_fit.py` 19.
Shared oracles are in `tests/model/_boundary_oracles.py`.

Both sides of every dispatch are evaluated directly, never through the
dispatcher alone. `test_boundaries.py`: Bessel resolution classes at the
class edges and the resolution guard; `required_m_max +/- 1` on
`channel_modes` and through `build_basis`; `m_max` extremes against a SciPy
sum; the Galactic regime refused even with `allow_truncated=True`; parity
on and off; the corner grid `gamma0 x B0 x mu x eta` of the line powers
(finite, `rel_err < 1e-3` between methods, no blow-up beyond 1e6 times the
reference, four corner cells pinned to 32-digit mpmath literals). `test_boundaries_corners.py`:
the product-cell grid `gamma0 in {1.01, 1.1, 2, 5, 20, 50} x B0 in {1e-2, 1,
10, 100}` G, product cells at two resolutions (`rel_err < 1e-3` per live
pair), the tensor route recorded (it degrades to 2e-3..3.5e-3 at
`gamma >= 20`), and the `(B0'/B0)^2` scaling along the `B0` axis. By
default it runs one cell per `gamma0` at the `B0` extremes `{1e-2, 100}`
with the channel at 10 `nu_B`. Only under `-m slow` do the interior
`B0 in {1, 10}` cells (12 tests) and the channel at 90 `nu_B`
(`required_m_max` 170..297, harmonics up to `m = 300`; 4 tests) run.
`test_boundaries_quadrature.py`: product versus tensor quadrature at
channel widths `{0.05, 0.2, 0.65}` (product converged between 48 and 96
outer nodes; tensor degradation recorded), channel support edges through
derivative order `N + 1 = 4` for every family on both sides, the smoothness
dispatch of `build_basis`, derivatives through a line on a support edge and
through an empty-cell transition, `gaussian` channels at `support_sigma in
{4, 6, 8}`. `test_boundaries_continuum.py`: the continuum `x_min` guard on
both sides with mpmath-literal pins of `F` and `G`, `eta -> +/-1`, and the
harmonic-versus-continuum comparison at `gamma in {10, 20, 50}` (`50` under
`-m slow`) and against pitch-averaged SciPy lines at `gamma = 20`. These are
the `E_phys` finite check, not a bound: the signed relative differences
(I, P) are recorded and pinned to 1e-3 absolute as a drift guard (measured
-1.8 %/-5.5 % at `gamma = 10`, -2.4 %/-3.7 % at 20, -0.6 %/-1.9 % at 50,
-2.5 %/-2.4 % for the pitch-averaged cell; the 24-vs-48-cell change is at
most 9e-5).

`test_boundaries_depth.py` sweeps the phase routes: `depth_ref in {0, 1e2,
1e4}` rad/m^2 (reference phases up to 9e10 rad), `tau Delta_depth in
{1e-3, 1, 10, 100}` across `depth_degree in {0, 1, 2, 4}` (the measured
Taylor error grows as `|tau|^{N+1}` and is covered by the `[extension]`
truncation bound of `eq: channel residual average` and by the package's
`basis_remainder` in both index layouts where the probe order is
validated; `GaussianScreen` stays exact at `tau sigma = 100` where the
Taylor route diverges), and the `N in {0..3}` x `L in {0, 4, 8}` grid
(exact on the polynomial oracle; shared columns agree across truncations
on the harmonic kernel; the `N = 3`, large-`L` shared-column case runs
only under `-m slow`).
`test_boundaries_fit.py` covers the statistics side: the `is_affine`
dispatch (affine maps obey superposition and reproduce `affine_pieces`;
non-affine maps violate it and refuse `affine_pieces`), `noise -> 0` down
to variances of 1e-300 through whitening, the identifiability SVD and the
log density, weights of 1e300, a single sample, and softmax logits
`+/-40` and `+/-700` against normalised weights. The BFGS cap `2000 +/- 1`
is in `test_nonlinear_boundaries.py`.

## 12.6 Executed README examples (`scripts/model_examples.py`)

The README section "Finite joint response and spectral fits" quotes the
printed output of the script (examples (b) and (d) are in
`scripts/model_examples_continuum.py`, (c) in `scripts/model_examples_fit.py`).
Example (a) is the benchmark regime with `independent_screen` declared and
`discrepancy="measured"`; example (b) is the continuum kernel at
`gamma0 = 3000`, `B0 = 5` uG, bump channels between 0.1 and 3 GHz, with the
Burn screen route; example (c) is `fit_linear` on synthetic continuum data
with the identifiability and feasibility reports; example (d) passes
`assumption_allowances` on a continuum `EmpiricalScreen` route with two
correlated rays (`screen_factorisation_bound` for `independent_screen`, a
declared zero for `isotropic_pitch`). Rerun the script after any change to
`syncem.model` and paste the new output into the README. The run of
2026-09-24 12:29, after the second review round, took 6 min 20 s wall time
(a: 346.2 s, of which 96.4 s is the basis build with its one convergence
rebuild and 147.2 s the remainder probe; b: 20.7 s; c: 5.7 s; d: 5.4 s);
all 126 quoted output lines of the README section appear verbatim in it.
Against the first-round run, the only changed outputs are the timings, the
`amplitude` slot of example (a) with `amplitude_uncertainty=0` (now
`bound 0.000e+00`, previously `estimate 0.000e+00`) and the added
`statistical_input` kind in example (c). In example (d) the screen bound
covers the measured screen error in every channel (0.094 against 0.093 of
`I` in the top channel).

The first 0.3.0 run of 2026-09-25 with JAX 0.10.0 took
1 min 56 s wall time on a shared machine (a: 78.2 s, of which 18.8 s is the
basis build with its convergence rebuild and 34.5 s the remainder probe;
b: 23.4 s; c: 5.7 s; d: 6.6 s); all 126 quoted output lines appear verbatim
in it. Against the 0.2.0 run the changed outputs are the timings and the
two printed null-space vectors of example (c): the null space has three
dimensions with singular values at roundoff, so the SVD's basis inside it
is not determined, while the projector onto it agrees with 0.2.0 to
1.3e-15 and the response matrix is bitwise unchanged. The same script with
JAX 0.10.2 prints the same numbers except the timings, other null-space
vectors and the finite-response differences of example (a) in the ninth
digit (1.52748223e-06 against 1.52748222e-06). Peak RSS of the whole script
was 10.2 GB with JAX 0.10.0 and 29.6 GB with JAX 0.10.2; example (b) alone
took 6.7 GB and 27.0 GB, as in the 0.2.0 tree (6.4 GB and 26.7 GB).

After the round-2 fixes (weight edges, `transfer_slab` scaling, per-group
symmetry rule, continuum chunk budget) the script was rerun on 2026-09-25 in
both environments, alongside the slow suites, so its timings are not
comparable and the README keeps the earlier ones. Every printed line
equals the earlier run of the same environment except the timings and the
two null-space vectors of example (c), which changed between runs of the
same environment as well. Peak RSS of the whole script was 6.57 GB with
JAX 0.10.0 and 8.42 GB with JAX 0.10.2 (`/usr/bin/time -l`).

After the round-3 fixes (the `transfer_slab` JVP rule and refusals, the
shared weight normaliser in `mixed_moments`, the probe budgets and the
batched example script) the script was rerun on 2026-09-25 in both
environments, one run at a time on an otherwise idle machine; the README
quotes the JAX 0.10.0 run. Wall time 1 min 43 s with JAX 0.10.0 (a:
77.5 s, of which 18.2 s is the basis build with its convergence rebuild
and 35.1 s the remainder probe; b: 14.4 s; c: 5.6 s; d: 3.7 s) and
1 min 50 s with JAX 0.10.2 (a: 85.3 s; b: 13.2 s; c: 6.1 s; d: 4.1 s).
Peak RSS of the whole script 6.07 GB and 6.97 GB; examples (b) and (d)
alone peak lower (Section 6.2). All 126 quoted lines
appear verbatim in the JAX 0.10.0 output. The JAX 0.10.2 output differs
from them only in the timings, the null-space vectors of example (c) and
the eighth and ninth digits of the finite-response differences of
example (a) (5.14411831e-07 against 5.14411821e-07 in channel 1).

After the round-4 fixes the script was rerun once with JAX 0.10.0, while
both fast suites ran on the same machine: 112 s wall time and 5.97 GB peak
RSS. All 120 quoted lines other than the six timing lines appear verbatim
in its output, so the README keeps the round-3 figures. It was not rerun
with JAX 0.10.2.

After the round-5 fixes the script reads the manuscript's saved results
from the verbatim copy `tests/model/reference/validation` instead of the
manuscript repository two directories above the checkout (the two files
are byte-identical). It was rerun once per environment on 2026-09-25,
while both fast suites ran on the same machine: 114 s wall time and
6.11 GB peak RSS with JAX 0.10.0, 123 s and 6.66 GB with JAX 0.10.2. All
120 quoted lines other than the six timing lines appear verbatim in the
JAX 0.10.0 output. The JAX 0.10.2 output differs from them, as after
round 3, in the eighth and ninth digits of example (a)'s finite-response
differences and in the null-space vectors of example (c). The README
keeps the round-3 figures.

## 12.7 Test inventory

Collected on 2026-09-25 from the final 0.3.0 tree with
`PYTHONPATH=. python -m pytest --co -q` (and `-m slow` for the split); both
environments collect the same 5196 test IDs:

| scope | collected | `slow` | fast |
|---|---|---|---|
| `tests/model` | 2091 | 62 | 2029 |
| legacy tests (outside `tests/model`) | 3105 | 1573 | 1532 |
| total | 5196 | 1635 | 3561 |

The same command on the 0.2.0 export (commit `b39cf0c`, JAX 0.10.0)
collects 1400 tests: 1211 in `tests/model`, 42 of them `slow`, and 189
legacy tests. The 3796 added tests are 3790 in the 36 new files listed in
Section 12.10, three in `test_docstrings.py` (112 -> 115) and three in
`test_remainder_probe_route.py` (35 -> 38). The third review round added
222 of them (seven new files with 210 tests, and 12 in
`test_transfer_scaling.py`). The fourth round, with the reference
provenance test added between rounds, added 280: six new files with 269
tests (`test_transfer_higher_order.py` 32,
`test_transfer_companion_boundaries.py` 49,
`test_transfer_extreme_jacobians.py` 53,
`test_weight_normalisation_hessian.py` 70, `test_symmetry_fixed_table.py`
63, `test_reference_provenance.py` 2), 9 in `test_probe_memory_budget.py`
and 2 in `test_transfer_refusals.py`. The fifth round added 2347: seven
new files with 2076 tests (`test_transfer_batched_reverse.py` 134,
`test_transfer_eager.py` 13, `test_transfer_expm_boundaries.py` 83,
`test_ad_transform_matrix.py` 1705, `test_ad_transform_matrix_nested.py`
10, `test_ad_transform_matrix_v020.py` 53,
`test_weight_normalisation_second_order.py` 78), and 271 in the rewritten
`test_weight_normalisation_hessian.py` (70 -> 341). The helper modules
`tests/_ad_matrix.py`, `tests/_ad_matrix_cases.py`,
`tests/_ad_matrix_model_cases.py` and
`tests/test_weight_normalisation_oracle.py` hold no tests. After the fifth
round, `tests/test_transfer_scale_and_budget.py` (30 tests) was added with
the last two fixes (Section 12.10). The per-file
counts quoted in Sections 12.1 to 12.5 and 12.10 match this collection.

The 1635 `slow` tests are opt-in (`-m slow` or `SYNCEM_RUN_SLOW=1`,
gated by `tests/conftest.py`; a plain run reports them as skipped): 1555
cells of `test_ad_transform_matrix.py`, 18 Hessian pins in
`test_ad_transform_matrix_v020.py`, 24 full-resolution benchmark cases in
`test_benchmark.py` (16 x 16 latent and 256 x 256 angular nodes), 16 in
`test_boundaries_corners.py`, 11 in `test_probe_taylor.py`, 9 in
`test_b_analytic_derivatives.py`, 1 in `test_boundaries_continuum.py` and
1 in `test_boundaries_depth.py`. Section 12.10 gives the suite runs.

## 12.8 Known limitations

* `E_phys` and `E_tail` are never bounded by the package; they are inputs.
* The Galactic harmonic regime (`m ~ 1e12`) is refused, not computed; the
  continuum kernel there does not bound its discrepancy from the harmonic
  reference, and its measured assumption terms cannot see pitch-angle
  dependence (Section 12.3).
* The tensor angular route resolves a narrow channel only when node lines
  fall inside it. `build_basis` refuses a channel that no node line reaches
  (strict, from the node geometry) and notes channels narrower than
  `4/min(n_mu, n_eta)` in `(nu_hi - nu_lo)/centre`. That threshold, and the
  reliability of the `numerical` estimate above it, are sampled (Section 6.1).
  A line just inside a support edge can give an underflowed zero response
  that the geometric test does not detect.
* Finite refinement checks and the refined-rule `numerical` envelope are
  `estimate` terms, not certificates; the remainder probe evaluates `H` at finitely
  many points and is an `estimate` unless envelopes are supplied.
* The order-`N+1` probe of `RemainderInputs.from_samples` evaluates the
  derivative tensor at every probe point; at `L = 8`, `N = 2` on the
  harmonic kernel this took about 146 s per point in 0.2.0 and takes about
  26 s for the first two points (compile included) and 7 s per further
  point in 0.3.0 (Section 8), so the README example still probes the
  reference point only, on a 16-atom discretisation.
* `statistical_input` accepts an `(n_real,)` array, a scalar (broadcast to
  every moment; `0` declares exact moments) or an `ErrorTerm` over `m`;
  other shapes raise `ValueError`.
* A screen-route or continuum prediction has an `unbounded` total unless
  every forced assumption gets a caller allowance
  (`assumption_allowances`); nothing checks that an allowance holds, and
  the inputs of `screen_factorisation_bound` (the ray standard deviation of
  the incident polarisation per line and `|Phi_R|`) are the caller's.
* With traced samples the Support checks cannot run: a declared-complete
  `excluded_tail` keeps its declared zero, and its note states that the
  Support hypothesis was not checked (shared by `predict` and
  `direct_channel_average`).
* `predict(samples=...)` repeats the refusal condition of
  `RemainderInputs.from_samples` (`N + 1` not in `certified_orders`) instead
  of catching its `ValueError`; the two must change together.
* The BFGS `bias_bound` is linearised at the optimum and leaves out prior
  and log-Jacobian curvature: an `estimate` whose linearisation error is not
  bounded (conservative with an informative prior). A nodal fit's
  `statistical_input` stays `unbounded` even with a declared discrepancy
  (the softmax gauge; a gauge-fixed pseudo-inverse is possible future work).
* `amplitude_uncertainty=None` stays `unbounded`; only an explicit concrete
  `0` declares the amplitude exact.
* The continuum examples still need more memory with JAX 0.10.2 than with
  0.10.0 (Section 6.2): example (b) peaks at 1.79 GB against 1.16 GB and
  example (d) at 1.12 GB against 0.85 GB.
* `syncem.transfer.transfer_slab` checks only its value. A derivative
  whose own value exceeds float64 overflows to inf without an error; this
  needs `eps` within a few orders of 1.8e308. A check on the tangent would
  be non-linear in the tangent and break transposition. For non-diagonal
  `K`, Jacobians in `S` and `eps` were tested up to `max|eps ds| = 1e307`,
  Jacobians in `K` and `ds` up to 1.7e308, second derivatives up to 1e306,
  and the value's derivative route at 1.7e308 in first order; `K = a I` up
  to 1.79e308. Third and higher derivatives were not tested at extreme
  scale.
* The value of `transfer_slab` carries the derivatives of `Phi S + G eps`
  (one extra 8x8 exponential, about twice the primal cost) once the
  exposure `k + max(0, -e(ds)) + max(0, e(max|K ds|))` reaches 896 in
  float64, and always in float32, whose cost was not measured. The
  threshold's margin (at least 54 binary orders below the first failure of
  the plain route) was measured on a grid of `|K|` in 1e-6..1e6, `ds` in
  1e-9..1e6 and `|K ds| <= 2e4`; outside that grid it is not established.
  Under `vmap` the choice is made for the whole batch (at every level of a
  nested `vmap`), and `transfer_los` makes it once per path, so one extreme member or slab doubles the primal
  cost of all. A user-written `lax.scan` over `transfer_slab` gets a
  `lax.cond` per slab, which cost 1.4x in `jit(grad)` in `eps` of a 64-slab path.
  `jit(grad)` in `K` of `transfer_los` measured 1.13 to 1.28x slower than
  before the round-4 fix, at high machine load and with the cause not isolated;
  compile time of `grad` and `hessian` grew about 1.6x, because
  `transfer_los` compiles two scans.
* `transfer_slab` and `transfer_los` raise on a non-finite result (0.2.0
  returned NaN or inf). Eager calls, whose cores are compiled once per
  shape with `equinox.filter_jit`, raise `EquinoxRuntimeError` with nothing
  on stderr; under an outer `jax.jit` the `equinox` error arrives as a
  `JaxRuntimeError` and a callback traceback is printed to stderr.
  The JVP rule makes derivatives with respect to `K` in `transfer_los`
  about 1.8 to 2.2 times slower than 0.2.0 at 64 slabs (`grad`, `jvp`,
  `hessian`; with `jax.scipy.linalg.expm` in the rule, 512 slabs gave
  `jacfwd` in `(eps, K)` 1.28 -> 3.35 s with JAX 0.10.0, not remeasured)
  and derivatives in `eps` alone faster. Reverse modes through a batched
  `vmap` in `K` are faster than 0.2.0 (`grad` of a sum over 16 rays 16 to
  18 ms against 32 to 33 ms).
* Since 0.4.0 the value's 5x5 exponential and the rule's 8x8 exponential
  are both `syncem._expm.expm_pade13` (`ceil(log2(|A|_1 / theta_13))`
  squarings). The value's error model `c u max(|K ds|_1, 1)` (`u = 2^-53`)
  is measured, not proven: `c <= 4.13` on 214 slabs (150 random, 24
  Faraday-dominated slabs at `2^(m+1) theta_13 (1 +- 1e-9)` for
  `m = 0..11`, 40 frequencies of a `moment_driven_slab_cgs` spectrum), and
  the tests assert `c = 16`. Strongly non-normal `K` beyond these sets are
  not covered. Where `ceil` exceeds `max_squarings` and `floor` does not,
  the value uses `floor` and keeps the 0.3.0 accuracy (up to about 1e-9
  for rotation-dominated slabs), so that the refusal set is unchanged.
  Bit-identity between eager, compiled and batched values rests on two
  XLA-specific measures (jitted exponentials and `E @ y0` as a sum of
  products), verified on 40 random scan paths and the test suite, not
  guaranteed by XLA. Compile times and the 512-slab derivative costs with
  `expm_pade13` were not measured.
* `d out / d ds = Phi (eps - K S)` (0.4.0) has the first-order bound
  `|Phi| gamma_5 (|eps| + |K| |S|) + gamma_4 |Phi| |r| + |Phi_hat - Phi| |r|`,
  `r = eps - K S`. The first two terms are rigorous; the propagator error
  is modelled as `64 u max(|K ds|_1, 1) max|Phi|` (measured at most 37 on
  the round-5 slabs, for an absorbing `K`), not bounded. The power-of-two
  scaling of `_length_rate` clips its exponent at `maxexp - 2 = 1022`, so
  the tangent overflows for `|K| |S|` beyond about `2^1534`, and entries of
  `eps` or `S` below `2^(i - 1022)` flush to zero after scaling.
* Third derivatives are tested in the normal range only
  (`tests/test_transfer_third_order.py`); `expm_pade13` uses the float64
  `theta_13` in float32 too, and since 0.4.0 so does the value, so the
  float32 `max_squarings` refusal begins at a norm 1.37 times higher than
  in 0.3.0 (`jax.scipy.linalg.expm`'s Pade-7 threshold `theta_7 = 3.93`).
  Float32 reverse mode for small sources is tested
  (`tests/test_transfer_scale_and_budget.py`).
* Weight normalisation on XLA CPU flushes to zero every weight whose ratio
  to the largest is below `2^-1022` (at most `n 2^-1022` of the mass).
* Second derivatives with respect to the weights are not refused.
  `w / sum(w)` (`rm._divide_by_sum`) has the custom JVP `rm._sum_tangent`,
  which repeats the plain division JVP's operations (values and first
  derivatives bit-identical to the round-4 state) and whose own JVP is the
  closed form `d2p[dr, y] = -((dr - p dR) Y + (y - p Y) dR) / R^2`, a rank-2
  form evaluated on `dr 2^-k` and `R 2^s`, summed and scaled once by the
  exact `2^(k + 2s)`. Log-weight Hessians are exact in every mode down to
  `max(w)` of about 1e-307; Hessians in `w` for `max(w) >= 2^-958` are exact
  or inf with the exact sign except under `jacfwd` over `jacfwd`. A refusal
  cannot separate the remaining cases from exact results, because a
  primal-only criterion would also refuse the log-weight Hessians at the
  same weights. Remaining behaviour, to be addressed in 0.3.1:
  - `max(w) < 2^-958`: every entry of a Hessian in `w` along unit
    directions exceeds float64; `jax.hessian`, `jacrev` over `jacfwd`,
    `jacfwd` over `jacfwd` and Hessian-vector products give NaN, and
    `jacrev` over `jacrev` gives infinities of the wrong sign in 10 of 16
    entries of `mixed_moments` (1e-300 and `2^-1022`) and 3 of 16 for a
    `JointMoments.from_samples` moment under jit. In the transposed
    division, the tangent of `R` forms `-(Y ct_j) / R^2` and `+2 m Y / R^2`
    as separate products that overflow before they cancel. A gauge
    reformulation (`r' = r K / R`, `K = stop_gradient(R)`) turns them into
    NaN but changes JAX 0.10.2 forward first-derivative rounding in 86 of
    1993 compared arrays.
  - `jacfwd` over `jacfwd` for `sum(w) < 2^-512`: the materialised second
    tangent of `p` has entries `(2 p_i - delta_ia - delta_ib) / W^2`,
    infinities of both signs that sum to zero, so any consumer's
    contraction `sum a_i d2p_i` is NaN, including consumers whose exact
    Hessian is representable only by cancellation (0 for a constant). A fix
    needs a second-order rule per consumer: for `G(p, args)`,
    `2^(k+2s) {G''[(x - pX)/Rb, (y - pY)/Rb] - G'[S/Rb^2]}` under one final
    scaling.
  - The RM variance under `jacfwd` over `jacfwd` with 16 weights at
    `max(w) = 2^-511` (exact entries up to `2^1022`) overflows in its own
    products `4 dmu_a dmu_b`: 31 inf, 2 of the wrong sign, 1 NaN, no finite
    wrong value. At 1e-200 a consumer with constant values (exact Hessian 0)
    gives `-inf` in `jax.hessian`, inside the documented criterion because
    its rounding bound `64 eps sum|terms|` itself exceeds float64.
  - A Hessian-vector product at `max(w) = 2^-1022` along `|v| = 2^-1033`
    loses accuracy (a reverse-mode intermediate is subnormal and flushed).
  The Hessian at `w` is `lambda^2` times that at `lambda w`, so rescaled
  weights avoid all of these.
* JAX 0.10.0 and 0.10.2 fail (`broadcast_in_dim ... operand ndim`) under
  `jax.hessian` of a sum over `vmap` of a jitted function when a constant
  such as `jnp.ones_like(x)` is passed into a `custom_jvp` inside another
  `custom_jvp`'s primal. The weight normaliser avoids the pattern; the
  minimal reproduction is in the T-004 round-5 record, not in the
  repository.
* With several invalid fields at once, the `PopulationSamples` constructor
  reports the first failing check of one compiled call, which can differ
  from the field order of 0.2.0.
* For a capped truncation `predict(samples=...)` gates the probe on `N + 1`
  in `certified_orders`, while `from_samples` checks every margin order
  `|beta| <= N + 1`; the gate is conservative. The channel smoothness
  requirement `N + 1` is also kept for capped truncations, although the
  margin can need fewer derivatives.
* At `N = 3` the analytic basis build peaks at 3.4 GB with JAX 0.10.2, most
  of it XLA compile memory, which the chunk budget does not bound.
* The nested-`jacfwd` probe of a `derivatives="autodiff"` harmonic kernel
  keeps the `4^q` budget division and is about 1.7 times slower than
  undivided (Section 8). `tangent_divisor` recognises the analytic
  harmonic kernel by `kernel.name == "harmonic"` and
  `kernel.derivatives == "analytic"`; a kernel-side hook would be cleaner.
* Two `fixed_table` closures under a symmetry whose tables differ only in
  dropped entries give equal moments but different records, so `assume`
  treats them as conflicting (Section 7.4).
* The AD-transform matrix (Section 12.10) leaves out the private
  `model.basis._build_core` (its derivatives are tested in
  `test_b_analytic_derivatives.py` and `test_basis_convergence.py`) and
  the private Taylor-rule path of `_bessel_recurrence`
  (`derivative_coefficients`, `taylor_neighbours`), and covers the normal
  floating-point range only. Its fast tier takes about 115 s with both
  environments running at once, close to a two-minute target. The script
  that computed its 0.2.0 pins is not in the repository.

* Response reduction and combination fits (Section 10.1, T-006):
  * Analytic grouping covers `ContinuumKernel` only. The harmonic and
    polynomial kernels get structural zeros only, and no harmonic identity
    is claimed.
  * Completeness of the relation set is proven for uncapped blocks only;
    capped layouts are checked on the cases listed in
    `tests/model/test_reduction.py`.
  * `check_rtol = 1e-10` and the rank decisions are float64 statements.
    Fractional scales outside the tested range `[0.02, 0.4]` are untested;
    as `eps` shrinks the relation weights `(s+1)/eps_B` grow and the check
    may fail and raise.
  * `max_sigma`, `rank_tol` and `cluster_rtol` are declared conventions. The
    retained set also depends on the noise model, masks, response, metric and
    reference scales. In the `[extension]` continuum SED example (Section
    10.1) the numerical rank sits 5.8 % above its cutoff (historical run).
  * Inside a cluster only the subspace is determined and the basis is a
    convention. The `beta` of a cluster are correlated by at most
    `(rho^2 - 1)/2`, `rho <= 1 + (m - 1) cluster_rtol s_max / s_min` for `m`
    members; the measured value is in the notes. `K`, `Pi` and `Cov_x` do
    not depend on the cluster basis.
  * `a_hat` is not a moment vector, and no feasibility test is implied.
  * Valued `unresolved` and `reduction_bias` terms need a declared
    coefficient bound; `coefficient_bounds` relies on the declared Support
    and amplitude bound and does not cover the excluded tail.
  * Affine parameter maps only; there is no combination route for
    `fit_bfgs` or `fit_nodal`.
  * Error budgets from `predict` are not injected into `data.discrepancy`
    automatically.
  * Eager and dense: not `jit` safe, `n_x <= 2000`.
  * Mode stability under quadrature refinement depends on the quadrature. At
    the coarse test quadrature (`n_eta = 16`, `n_nodes_F = 64`, `n_nu = 8`)
    against 1.5 times the nodes, the retained subspace turned by 7.6e-3 rad
    and `beta_hat` moved by up to 0.37 `beta_sigma`; the example quadrature
    stays below 1e-3 rad and 0.1 `beta_sigma`.

## 12.9 Docstring conventions

Every public module docstring names its manuscript labels (`LABEL`),
units, shapes and what it does not certify; every public class carries a
`LABEL` attribute or a label in its docstring (`[extension]` for
additions), and every public docstring states its assumptions and limits
or points to the module docstring that does. `tests/model/test_docstrings.py`
checks these statements textually over 22 modules and 97 public objects
(it does not check that the statements are correct; the numerical tests
do that). It also checks that this document names every keyword of the
documented `predict`, `direct_channel_average`, `build_basis`,
`basis_convergence` and fit signatures, and that neither this document nor
the README repeats a statement superseded in the second review round.
Finite numerical checks are called "validated" (finite checks, not
certificates) in the docstrings; `test_remainder_probe_route.py` scans them
for positive "certif*" claims.

## 12.10 0.3.0 acceptance (task T-004)

Two environments, run from the worktree with `PYTHONPATH=.`:

| name | versions |
|---|---|
| JAX 0.10.0 | JAX 0.10.0, Equinox 0.13.7, NumPy 2.3.5, SciPy 1.16.3 |
| JAX 0.10.2 | JAX 0.10.2, Equinox 0.13.8, NumPy 2.5.3, SciPy 1.18.1, no mpmath |

At 0.2.0 the JAX 0.10.2 environment failed 7 tests and skipped 10: the five
extreme-weight tests (`5e307 / 1e308` evaluates to 0 there; see the
changelog), the exact-zero gap of `required_m_max +/- 1` (3.85e-34),
the reverse-mode memory test (an absolute 16 GB cap against 25 GB), and 10
skips for the absent mpmath. In 0.3.0 the weights are normalised through
an exact power of two, the gap test uses the summation tolerance
`2 gamma_K sum |x_i|` (`K = n_nodes + m_max`, Higham eq. 4.4; an estimate,
since `sum |x_i|` assumes well-conditioned Bessel sums), and the memory test
checks `grad <= 2 jacfwd` together with an absolute cap of 2e8 bytes of XLA
temporaries (measured 3.3e7 to 4.0e7 bytes in both environments). The
fit-integration covariance test compares with `pinv(F)` and
`pinv(G_w) pinv(G_w)^T` in the 2-norm, with tolerance
`2 cond(X) eps ||oracle||` per oracle; the constant 2 is measured (misfit
ratios 0.05 to 0.24), not a strict bound, and a relative perturbation of
1e-6 gives ratios of 10.6 or more.

New test files (tests collected; `slow` in parentheses):

| file | tests | establishes |
|---|---|---|
| `tests/test_weight_normalisation.py` | 48 | `w / max(w)` to one ulp and bit-identical to the 0.2.0 division in the normal range; public averages at maximum weights 4e307, 1e308, 1.79e308, 1e-300 and `2^-1022` (whose subnormal companions keep their ratios), eager and jit; gradients and Hessian against analytic oracles; refusal of invalid weights including `-5e-324` |
| `tests/test_weight_normalisation_edges.py` | 50 | a subnormal largest weight refused through four entry points, eager and jit, and under `grad`, `jacfwd`, `jit(jacfwd)`, `hessian` and `jvp`; forward derivatives at `max(w) = 2^-1022` against the oracle, including a unit tangent on every weight; float16, bfloat16 and float32 weights against a float64 oracle (4e-16), with the samples' dtype kept; float8 refused; `[-5e-324, 1]` refused under jit; the XLA CPU flush thresholds (skipped off CPU) |
| `tests/test_transfer_scaling.py` | 36 | `transfer_slab` at `max\|eps ds\|` in {4e307, 4.6e307, 1e308, 1.79e308}, eager and jit, against `S + eps ds` (`K = 0`, 4e-16) and the analytic slab (`K = I`, 4e-15); `eps ds` of 1.5e308 reached through `ds`; the documented flush of small entries; `jacrev` and `jacfwd` to 1.79e308 against `(1 - e^-a)/a I`, `a` in {0, 2, 50}; bit-identical to 0.2.0 for `max\|eps ds\| < 1` |
| `tests/test_transfer_derivatives.py` | 93 | the JVP rule of `transfer_slab`: for a thick and a weak non-diagonal `K` at `max\|eps ds\|` from 1e297 to 1e307, eager and jit, `jacfwd` and `jacrev` in `eps` equal `G` and in `S` equal `Phi` (SciPy `expm` of the 8x8 block, 1e-13 of the largest entry); `d out/d ds = Phi (eps - K S)`; Hessians in all 25 inputs finite, symmetric, equal across forward-over-reverse, reverse-over-forward and forward-over-forward, with the `eps`-`K` block equal to SciPy `expm_frechet`; plain autodiff of the primal reproduced to 1e-13 in the normal range; the primal bit-identical to the plain implementation (float64 and float32, eager and jit); `transfer_los` in both modes, jit and vmap, at scales 1 and 1e306 |
| `tests/test_transfer_refusals.py` | 26 | eight non-finite cases refused with their cause (`eps ds` overflow, `max_squarings` exhausted, `K = 1e12 I`, gain `-800 I`, accumulation `S = 1.5e308`, `eps = 1e308` through an absorbing `K = 1e-3 I`, NaN in `K`, inf in `S`, NaN `ds`), eager and jit, the overflow cases with the message "the result overflowed float64 (accumulated intensity ..."; `jacfwd` and `jacrev` of refused slabs, including `jit(jacrev)`; vmap with one bad member; `transfer_los` refuses inside the scan, also a 3-slab path with `eps = 1e308` through absorbing slabs; `max\|eps ds\| = 1.79e308`, optical depth 1e6 and gain `-700 I` are not refused; exception types pinned (`EquinoxRuntimeError` eager, `JaxRuntimeError` under jit) |
| `tests/test_transfer_higher_order.py` | 32 | second derivatives through the value: `jacfwd` of the `jvp` primal for a thick (`ds = 20`) and a weak (`ds = 1`) `K` at scales 1, 1e297, 1e303, 1e306, eager and jit; two chained slabs in all four second-order nestings and their full Hessian's symmetry; `transfer_los` with `jacfwd` over the `vjp` primal, the `linearize` primal and `jacrev` in `K`, eager and jit, on normal, extreme and mixed paths; a 3-slab path's Hessian in four orders against the 8x8 reference, and symmetric; all against plain autodiff of `Phi S + G eps` (1e-13; measured at most 6e-16); the primal bit-identical over 300 random slabs under jit and 60 eager, sources 1e-300 to 3e307, also as a `jvp` primal; `-0.0` kept; a vmap batch mixing normal and extreme rays |
| `tests/test_transfer_companion_boundaries.py` | 49 | boundary validation of the value's derivative dispatcher: threshold pinned (896, and 0 in float32); the plain and companion methods called directly agree with each other and with the reference at `T - 8`, `T - 1`, `T`, `T + 1`, `T + 8` for thick and weak `K` at `ds` 1 and 20; at sources 1, 1e-300, 1e250, 1e297, 1e306 and 1.7e308 the dispatcher's route is exact and finite in forward and reverse mode, and its derivatives equal those of the chosen method bit for bit; the per-path routing of `transfer_los` at `T - 1` and `T`; the plain method fails at 1e306 (regression) |
| `tests/test_transfer_extreme_jacobians.py` | 53 | `jacfwd` and `jacrev` in `K`, eager and jit, for thick and weak `K` at `ds` 1 and 20 with `max\|eps ds\|` 1e308 and 1.7e308, against SciPy `expm_frechet` (1e-13; measured at most 3e-15); the `dPhi S` term with `\|S\| = 1.5e308`; `d out/d ds` near 1.7e308 in both modes finite and against `max(\|eps\|, \|K\| \|out\|)`; `_split_exponent` pinned (0 up to 1e154, 512 at 1.7e308) |
| `tests/test_weight_normalisation_mixed.py` | 23 | `mixed_moments` at `max(w) = 2^-1022`: a unit tangent on every weight gives an exact zero tangent, eager and jit; non-uniform tangents, `grad`, `jacfwd` and `jacrev` against the oracle `dE[g]/dw_k = (g_k - E[g]) / W`; the Hessian at `max(w)` in {1e-150, 1, 1e150} against `-(g_k + g_l - 2 E[g]) / W^2` |
| `tests/test_weight_normalisation_hessian.py` | 341 | against the exact `Fraction` oracle of `test_weight_normalisation_oracle.py` (`H = J^T F'' J + sum F'_i Hp_i`, softmax form for log-weights; cross-checked against float64 division and `jax.nn.softmax` at unit scale) for `mixed_moments`, the RM variance and a `JointMoments.from_samples` moment: log-weight Hessians at shifts 0, -300, -690, -700, -708 in five modes (`jax.hessian`, `jacfwd`-`jacfwd`, `jacrev`-`jacrev`, `jacrev`-`jacfwd`, Hessian-vector products), eager and jit; Hessians in `w` at `max(w)` in {1, 1e-100, `2^-511`, 1e-160, 1e-200} exact within `64 eps` times the sum of the term magnitudes, or inf with the exact sign, in every mode but `jacfwd`-`jacfwd`; `jacfwd`-`jacfwd` exact while `sum(w) >= 2^-512` and never finite below; unit-direction Hessians for `max(w) < 2^-958` never finite; 16 weights at `2^-511` and `2^-509` |
| `tests/test_weight_normalisation_second_order.py` | 78 | the closed-form rule of `rm._sum_tangent`: primal, `jvp` in four directions, `vjp`, `jacfwd` and `jacrev` bit-identical to the round-4 formulation for seven weight cases, eager and jit; the forward second tangent of `w / W` exact or signed inf from 1 to `2^-1022`; boundary validation of the two second-order routes (closed form and the transposed division) at `2^-958 2^{-2..2}`, agreeing within 1e-13 and with the oracle, and at extremes `n` in {2, 64}, ratios down to `2^-400`, `log2 max(w)` in {0, -700, -960, -1015}; `n = 1` exactly 0 in every mode; small-direction Hessian-vector products in the headroom region; log-weight Hessians under `vmap` in four modes and of a sum over `vmap` (block diagonal, off-diagonal blocks exactly 0); third derivatives in four nestings against the plain division; float32 weights |
| `tests/test_weight_normalisation_errors.py` | 55 | eager refusals of four kinds of invalid weights through nine entry points and of non-finite samples through six raise `EquinoxRuntimeError` (not a `JaxRuntimeError`) with nothing on stderr and no callback log; `PopulationSamples` value refusals eager and under `filter_jit`; product weights bit-identical to per-marginal normalisation, masses 1e300 and 1e-300 included |
| `tests/test_transfer_batched_reverse.py` | 134 | `grad`, `vjp`, `jacrev`, `hessian` and Hessian-vector products of a sum over `vmap` in `K`, in `ds` and in both, for `transfer_slab` and `transfer_los` (per-ray `K`, per-slab `ds`), eager and jit, at source scales 1 and 1e306, against forward-mode autodiff of the 8x8 `jax.scipy.linalg.expm` reference (1e-13 of the largest entry per block); `grad` of the sum over `vmap` equal to `vmap` of `grad`; projections pinned to 0.2.0 (rtol 1e-12); a spectrum of `moment_driven_slab` over 8 frequencies, `grad` and Hessian in `(M0, L)` against `jacfwd` and 0.2.0 |
| `tests/test_transfer_scale_and_budget.py` | 30 | reverse- and forward-mode derivatives in `K` for small sources against a float64 forward-mode reference: float32 at `ds = 20` (sources 1 to 1e-20) and `ds = 1` (1e-18 to 1e-25), float64 down to 1e-290; `max_squarings` given as numpy integers or integral floats (eager, `jit`, `grad`, `transfer_los`) and refused when non-integral, negative, a string or `None` |
| `tests/test_transfer_eager.py` | 13 | a second eager call with the same shapes compiles nothing (`jax_log_compiles`), for `transfer_slab` at scales 1 and 1e306 and with `max_squarings=40`, `transfer_los` with scalar and per-slab `ds`, eager `grad` in `K`, `moment_driven_slab` and `moment_driven_slab_cgs`; eager refusals raise `EquinoxRuntimeError` with nothing on stderr and no error log |
| `tests/test_transfer_expm_boundaries.py` | 83 | boundary validation of `expm_pade13`: `n` and `n + 1` squarings evaluated directly at `theta_13 2^m (1 - 1e-9, 1, 1 + 1e-9)`, `m` in {0, 1, 3, 10, 20, 31}, for thick, weak and rotation-dominated `K`, against each other and SciPy within `1e-14 2^m`; the Frechet derivative against SciPy `expm_frechet` at the thresholds; `\|K ds\|` down to 1e-300; the `floor` count's error just below the next threshold pinned (regression); the `max_squarings` NaN threshold equal to `jax.scipy.linalg.expm`'s at budgets 0, 3 and 5; a `vmap` batch needing 0, 5, 20 and 31 squarings equal per member to 1e-15 in value and `grad` of the sum |
| `tests/test_ad_transform_matrix.py` | 1705 (1555) | 19 entry-point families and 63 argument groups under 27 transforms (1701 cells), each against jitted forward-mode autodiff of an independent plain-`jnp` reference (`tests/_ad_matrix_cases.py`, `tests/_ad_matrix_model_cases.py`) within 1e-12 of the largest entry per block, all entries finite; the fast tier (150) runs every transform on five groups and the batched-reverse transforms on `transfer_los`, `moment_driven_slab` and `harmonic_lines`; three self-tests of the harness (a rule wrong only at second order is flagged; a `stop_gradient` tangent raises in reverse mode; the block-scaled comparison) |
| `tests/test_ad_transform_matrix_nested.py` | 10 | the `lax.cond` on `any_member` stays a `cond` in the jaxpr under two and three `vmap` levels; the helpers' values under every batching pattern; `grad` and `hessian` of sums over double and triple `vmap` of `transfer_slab` with members needing 0 to 9 squarings, eager and jit (1e-12); `K` batched at the outer or inner level only; nested `vmap` of `transfer_los` with a member on the companion route at 1e306 (Stokes vectors bit-identical, the contracted scalar within 2 ulp, gradients within 1e-13) |
| `tests/test_ad_transform_matrix_v020.py` | 53 (18) | projections of the matrix references' values, Jacobians and Hessians and of the package's values and Jacobians against 0.2.0 (computed once with the 0.2.0 export aliased as `syncmoments`), within 1e-12 |
| `tests/test_bessel_autodiff_accuracy.py` | 4 | the docstring claim of `bessel_jn_neighbours`: third autodiff derivatives at `n = 1`, `x = 1e-6` off by more than 1, the recurrence within 1e-15 of SciPy through order 3 |
| `tests/model/test_probe_memory_budget.py` | 18 | `tangent_divisor` per kernel (`4^q` for the continuum, unknown and `"autodiff"` harmonic kernels, 1 for the analytic harmonic kernel and for `q = 0`); the nested-`jacfwd` probe and margin envelope run at `chunk_budget // 4^q` on the continuum kernel and at `// 4`, `// 16` on the `"autodiff"` harmonic kernel, and see the full budget on the analytic harmonic kernel, including a capped margin envelope; `angular_residual` caps its batch; blocked and unblocked probes agree to 1e-13 on the continuum and both harmonic routes; the refined continuum kernel keeps a user `chunk_budget`, and the convergence estimate does not depend on it |
| `tests/model/test_example_continuum_budget.py` | 2 | the example script's `incident_polarisation` maps in batches of `samples_per_step` and equals the full vmap to 1e-13 |
| `test_memory_numerics.py` | 26 | `bessel_jn_neighbours` against SciPy `jv`/`jvp` over the resolution classes (rtol 2e-12) and against `bessel_jn_and_prime`; AD derivatives against SciPy and Richardson differences; `chunk_plan` bounds; projections and their `jacfwd` invariant under blocking, at and one below the dispatch threshold; XLA temporaries of nested second-order `jacfwd` at the benchmark below 2e8 bytes and below half of the `derivatives="autodiff"` figure (measured 7.8e7 / 8.6e7 against 2.37e8 / 5.65e8 bytes, JAX 0.10.0 / 0.10.2), so a regression to tangents through the Bessel quadrature fails in both environments |
| `test_kernel_chunking.py` | 9 | `sample_batch` within the kernel budget; harmonic and continuum direct averages independent of the budget (1e-13 per Stokes block) with compiled temporaries at a small budget below 1/4 of an unbounded one; continuum projections, second `jacfwd` and basis columns independent of the budget; budget validation and provenance |
| `test_harmonic_doc_claims.py` | 4 | textual: the derivative claims of `_harmonic_taylor`, `harmonic` and `_harmonic_cells` (affine-follow cells and the edge-line coincidence; the `"autodiff"` rule is not bit-identical to 0.2.0) and the memory statement naming the sample-vmapped path |
| `test_bessel_recurrence.py` | 27 | the recurrence band against SciPy (5.7e-13 of the band maximum), derivatives to order 4 (2.1e-10), Taylor coefficients; a jaxpr check that no array under third-order `jacfwd` of `harmonic_lines` carries both the node axis and a tangent axis |
| `test_b_analytic_derivatives.py` | 21 (9) | `"analytic"` against `"autodiff"` per Stokes block and derivative order at the 12 `(gamma0, B0)` corners (channel centres off the edge-line coincidence), `N = 0..3`, both angular routes, the affine-cell coincidence, one edge-line coincidence case and the benchmark; outer `grad`/`jacfwd` in `gamma0` |
| `test_capped_derivatives.py` | 42 | capped columns equal the uncapped columns on the retained rows (rtol 1e-13); the direction plan has minimal cost for every cap in `{None, 0..3}^2` at `N = 1..4` |
| `test_lower_set_truncation.py` | 560 | retained rows against brute force for `N = 0..3` and every cap in `{None, 0, 1, 2}^3`; the margin identities and the counterexample of Section 8.1 |
| `test_lower_set_remainder.py` | 10 | `margin_H` and `margin_moments` against exact polynomial derivatives; `\|predict - direct\| <= basis_remainder` for capped bases in both layouts |
| `test_probe_taylor.py` | 20 (11) | the `angular_taylor` probe against the `jacfwd` probe (rtol 1e-12), margin envelopes, the symmetric Frobenius identity |
| `test_symmetry_assumptions.py` | 11 | pinned and derived free counts; exact zeros and equal predictions for symmetric populations; `V = 0` under field reversal; measured discrepancies of asymmetric populations; combinations, jit and `jacfwd` |
| `test_symmetry_factorisation.py` | 30 | the per-group symmetry rule of Section 7.4: pinned and derived counts for `fully_independent` with each symmetry and for `{eta} \| rest`; zero odd-`l` and odd-`k` rows in the map output; exact product populations reproduced to 1e-14 with Jacobian rank `n_free`; measured discrepancy `\|m_joint\|` on the dropped rows of an asymmetric population; the `fully_independent` count under caps |
| `test_symmetry_fixed_table.py` | 63 | a `fixed_table` under field reversal or pitch symmetry on `mu` and `eta` singletons, a joint `(mu, eta)` group and the partition `{mu} \| rest`, at `(1, 1, 0)`, `(3, 1, 1)`, `(2, 2, 2)` and `(8, 8, 2)`: `build` and `assume` give identical specifications, gathers, labels, records and bitwise-equal moments, which equal an oracle built without the symmetry from symmetrised tables (1e-15); nonzero dropped entries give bitwise the same moments; wrong shapes, including the reduced table, refused on both routes with the full shape named; jit and `affine_pieces`; a `gamma` table unchanged |
| `test_reference_provenance.py` | 2 | the saved benchmark results record the SHA-256 of the copied `full_response.py` and `full_response_product.py`; the copy lies inside the repository |
| `test_truncation_provenance.py` | 29 | `max_orders` in basis provenance, `Prediction.to_dict`, `JointMoments.to_dict` through strict JSON; rebuilt truncations equal the originals; the new exports |

Basis equality with 0.2.0 (every column within 1e-12 of the largest column
of its Stokes block, `Re` and `Im` of `P` separately): the benchmark
`(8, 8, 2)`, `(2, 2, 3)`, the tensor route `(4, 4, 2)`, the affine-cell
coincidence `gamma0 = 3 (1 + 1e-9)`, and the corners `gamma0 = 1.01,
B0 = 10`; `gamma0 = 50, B0 = 100, N = 3`; `gamma0 = 2, B0 = 1e-2, N = 3`;
`m_max = 300` give a worst difference of 5.2e-14 (JAX 0.10.0) and 6.8e-14
(JAX 0.10.2 against the 0.2.0 bases built with JAX 0.10.0). The manuscript
benchmark (`-m slow tests/model/test_benchmark.py`) reproduces the saved
finite predictions to 5.55e-10 of channel `I` and the second-order errors
1.644172e-4 and 1.753102e-3 in both environments.

Suite runs of 2026-09-25 on the finished tree after the round-3 fixes
(2539 tests collected, 62 of them `slow`; the two environments at once on
one machine, after the README example runs):

```
-m "not slow"  JAX 0.10.0: 2477 passed, 62 deselected, 2 warnings in 1392.16s
-m "not slow"  JAX 0.10.2: 2477 passed, 62 deselected, 2 warnings in 1446.20s
-m slow        JAX 0.10.0: 62 passed, 2477 deselected in 926.17s
-m slow        JAX 0.10.2: 62 passed, 2477 deselected in 924.50s
```

After the round-4 fixes, 2819 tests collected (62 `slow`), the two
environments at once on one machine; the fast runs alongside one run of
the README example script, the slow runs after them:

```
-m "not slow"  JAX 0.10.0: 2757 passed, 62 deselected, 2 warnings in 1654.70s
-m "not slow"  JAX 0.10.2: 2757 passed, 62 deselected, 2 warnings in 1713.59s
-m slow        JAX 0.10.0: 62 passed, 2757 deselected in 902.43s
-m slow        JAX 0.10.2: 62 passed, 2757 deselected in 896.42s
```

No test fails or is skipped in either environment. The two warnings are
NumPy overflow warnings inside `numpy.linalg` from
`test_nonlinear_regressions.py::test_fit_bfgs_from_zero_returns_on_fitted_gaussian_screen`
(two parametrisations). The benchmark numbers above are the `record_property`
values of the previous slow run (before round 2); these runs pass the same
pins. Lint with JAX 0.10.0's Python: `ruff check syncmoments tests scripts
docs/conf.py` and `black --check syncmoments tests scripts docs/conf.py`
pass. The documentation builds with `sphinx -b html -W --keep-going` under
Sphinx 8.2.3 and 9.1.0 without warnings (9.1.0 failed on three ambiguous
cross-references to `P` in the `CumulantExpansion` docstring, as in 0.2.0).
This run of `scripts/review_radiation.py` produced the
[archived radiation report](https://github.com/zzhang0123/syncem/blob/v0.9.0/review-results/radiation.json).
All 2401 numerical entries matched the 0.2.0 record. Only the timestamp,
module names and file hashes changed. New runs write a local copy to
`review-results/radiation.json`.

Packaging changes made between the third and fourth review rounds:

* The manuscript's `validation/full_response.py`,
  `validation/full_response_product.py` and
  `validation/full_response_results.json` are copied byte for byte into
  `tests/model/reference/validation`, so the benchmark and projection
  tests run without the manuscript repository (they previously read an
  absolute path to it). `tests/model/reference/README.md` gives the SHA-256
  of each file and the update procedure; `test_reference_provenance.py`
  checks that the saved results record the hashes of the two copied
  scripts and that the copy lies inside the repository. ruff and black
  exclude the directory, and the copy must not be edited.
* `pyproject.toml` uses PEP 639 licence metadata (`license = "MIT"`,
  `license-files = ["LICENSE"]`) with `setuptools>=77`, replacing the
  TOML table that setuptools deprecates.
* `MANIFEST.in` adds `CHANGELOG.md`, `.readthedocs.yaml`, the tests
  (`*.py`, `*.json`, `*.md`, so `tests/model` and the reference copy), the
  scripts and the documentation sources to the sdist, without
  `docs/_build`. The round-3 sdist had only the top-level
  `tests/test_*.py` files.
* The inventory counts of Sections 12.1 to 12.7 and this section were
  rechecked against `pytest --co`.

Changes of the fifth review round (details and measurements in the
changelog, 0.3.0):

* `transfer_slab`'s derivative rule takes its 8x8 propagator exponential
  from `syncem/_expm.py::expm_pade13` (Pade 13, `ceil` squaring
  count, a squaring `lax.cond` on `any_member`, per-member selection by
  `batched_only`) instead of `jax.scipy.linalg.expm`. Reverse mode through
  `vmap` and nested `vmap` over batched `K` or `ds` works; it raised
  `NotImplementedError` (transpose of `stop_gradient`) after round 4.
  Values are bit-identical; derivatives moved toward mpmath, by up to
  1.9e-10 relative on random slabs and up to 5e-6 in rotation-dominated
  slabs that need many squarings (`|K ds|` about 80 to 2e4), where 0.2.0's
  derivatives erred by that much and the new ones by at most 9e-13. The
  propagators' Pade coefficients are held at the exact scale `2^-40`, so
  the transposed solve no longer divides cotangents by `b_0 = 6.5e16`
  (float32 reverse mode for small sources); `max_squarings` is coerced to a
  Python int before the compiled cores. A reparametrisation `K_s = sg(K) + (K - sg K) 2^a` was
  rejected because it scales every derivative order by `2^a` while the
  rule removes the factor once (Hessian error 1e3 at `max|eps ds| = 1e160`),
  and a materialised-Jacobian rule because it cost 1.3 to 3.6 times more.
* The public transfer cores are compiled with `equinox.filter_jit`: eager
  calls no longer recompile a `lax.cond`, and eager refusals of
  `transfer_los` raise `EquinoxRuntimeError`.
* The second-derivative refusal of the weight normaliser is removed in
  favour of the closed-form second tangent (Section 12.8); values and first
  derivatives are bit-identical to round 4 (1993 arrays, both
  environments).
* The AD-transform matrix (1701 cells) and its nested-`vmap` regression
  file; the `custom_vmap` rules of `any_member` and `batched_only` re-enter
  themselves so that every enclosing `vmap` level reduces or selects per
  member.
* `scripts/model_examples.py` reads the reference copy in
  `tests/model/reference` (Section 12.6).

After the round-5 fixes, 5166 tests collected (1635 `slow`), the two
environments at once on one machine, the fast runs alongside one run of
the README example script per environment, the slow runs after them:

```
-m "not slow"  JAX 0.10.0: 3531 passed, 1635 deselected, 2 warnings in 1889.05s
-m "not slow"  JAX 0.10.2: 3531 passed, 1635 deselected, 2 warnings in 1953.80s
-m slow        JAX 0.10.0: 1635 passed, 3531 deselected in 2259.91s
-m slow        JAX 0.10.2: 1635 passed, 3531 deselected in 2257.94s
```

No test fails or is skipped in either environment. The two warnings are
the NumPy overflow warnings named above. After the last two fixes (Section
12.10, round 5) the 20 files that reach the transfer code were rerun in both
environments on the final tree (5196 tests collected):

```
tests/test_transfer_*.py, tests/test_ad_transform_matrix*.py and 7 more, -m "not slow"
  JAX 0.10.0: 916 passed, 1573 deselected in 475.93s
  JAX 0.10.2: 916 passed, 1573 deselected in 477.64s
test_ad_transform_matrix*.py -m slow -k "transfer or moment_driven or slab or los"
  JAX 0.10.0: 565 passed, 1203 deselected in 924.98s
  JAX 0.10.2: 565 passed, 1203 deselected in 903.04s
```

Lint (ruff
and black with JAX 0.10.0's Python, as above) passes, and the
documentation builds with `-W` under Sphinx 8.2.3 and 9.1.0 without
warnings.

The repository URL (`github.com/zzhang0123/syncmoments`), the
documentation URL (`syncmoments.readthedocs.io`) and the PyPI project
`syncmoments` named in `pyproject.toml`, the README and `docs/conf.py`
did not resolve when the round-3 review checked them; the repository
rename and the Read the Docs and PyPI projects must exist before release.

## 12.11 Response reduction and combination fits (task T-006, core)

Section 10.1. New tests, 123 in seven files (one `slow`), with fixtures and
NumPy oracles in `tests/model/_reduction_fixtures.py`:

| File | Tests | Content |
|---|---|---|
| `test_reduction.py` | 38 | `C = H T = H L Q` over scales, `N`, `depth_degree` and caps; group counts; jet-rank completeness oracle; manuscript `T`; relation (R) at other scales; structural zeros; data independence; layout; invalid inputs; `lq_qr` against `lq_svd` |
| `test_reduction_scope.py` | 13 | kernel fallback and refusal; the continuum identity failing on the harmonic kernel; `check_rtol` on both sides; declared, redundant and approximate relations; no promotion of numerical near-dependences; perturbed `T` detected |
| `test_combinations.py` | 20 | grouped against ungrouped under one metric; representative invariance; the `H`-only SVD rejected; diagonal and dense metrics; dense noise; masks; observing response; fixed amplitude; affine maps; agreement with `fit_linear`; legacy defaults; invalid inputs |
| `test_combinations_accuracy.py` | 14 | `K C = Pi` on the kept rows within `16 u cond` with every numerical mode retained (8 to 16 channels, dense noise) and for a retained pair split by less than `cluster_rtol s_max`, against the NumPy oracle and at equal rank against `fit_linear`; the `beta` correlation of a split cluster within `(rho^2 - 1)/2` and noted; `slot_status` at `PI_RTOL` and the per-slot `unresolved` entry; pivot ties at 1e-11 |
| `test_combinations_modes.py` | 13 | `max_sigma`, `rank_tol` and `cluster_rtol` boundaries (dispatcher and full fit, `max_sigma` 1e-6 to 1e6); adjacent selections; extreme thresholds; partition of the directions; repeated singular values; signs |
| `test_combinations_errors.py` | 15 | Monte Carlo covariance (4000 draws); the `K delta` identity; attained envelopes; bias kinds; drift guard against `fit_linear`; unresolved and approximate-reduction terms; coefficient bounds; observables; `inflate` |
| `test_combinations_recovery.py` | 10 | noise-free recovery; null and weak perturbations; map range; mode stability under quadrature refinement (one `slow`); scales 0.02 and 0.4; strict JSON |

The historical fit of main.tex Section 5.3 was repeated through the new
API with the historical data vector and a freshly built basis (72 channels,
`n_eta = 64`, `n_nodes_F = 128`, `n_nu = 24`): the reduction reproduces the
historical 30 rows of `T`, the fit keeps 9 modes at numerical rank 26
(`rank_margin` 1.058), `chi2 = 55.23607` on 63 degrees of freedom, the top
16 singular values agree with the historical ones to 2e-14 relative and the
estimator to 1.7e-14 relative of its largest entry. Rows inside clusters
differ from the historical ones by an in-cluster rotation (canonical bases);
the cluster subspaces agree to 3e-15. This is a finite check of one
configuration; the example script and its slow test repeat it with an
independent direct integration.

## 12.12 0.4.0 acceptance (tasks T-006 and T-007)

The environments are those of Section 12.10. Collected on 2026-09-26 with
JAX 0.10.0 and with JAX 0.10.2 (the same counts) from the final working
tree (T-006 and T-007 not yet committed) with
`PYTHONPATH=. python -m pytest --co -q` (and `-m slow`):

| scope | collected | `slow` | fast |
|---|---|---|---|
| `tests/model` | 2251 | 64 | 2187 |
| legacy tests (outside `tests/model`) | 3416 | 1597 | 1819 |
| total | 5667 | 1661 | 4006 |

The same command on the v0.3.0 tag collects 5196 (1635 `slow`). The 471
added tests are 284 in the four transfer files below, 132 in eight model
files (the seven of Section 12.11 and `test_sed_example.py`), 18 in
`test_docstrings.py` (115 -> 133) and 10 in `test_certif_wording_fit.py`
(19 -> 29), both parametrised over the new modules, 13 in
`test_docs_fences.py` (added after the 0.3.0 release) and 14 in
`test_docs_tables.py`.

New test files of T-007 and the example (tests collected; `slow` in
parentheses):

| file | tests | establishes |
|---|---|---|
| `tests/test_transfer_value_accuracy.py` | 36 | the value against 40-digit mpmath literals for 3 Faraday-dominated slabs just below `2^(m+1) theta_13`, 3 frequencies of the `moment_driven_slab_cgs` spectrum and 3 random slabs, eager, jit and `jit(vmap)`, within `16 u max(\|K ds\|_1, 1)`; a regression record that the 0.3.0 value misses the same truths by 19 to 800 times that; `PRIMAL_CASES` in float64 and float32; 40 random slabs recomputed with mpmath (skipped without it) |
| `tests/test_transfer_value_boundaries.py` | 172 | boundary validation of the value's squaring count at `\|M\|_1 = theta_13 2^m`, `m` in {0, 1, 3, 10, 20, 31}, below, at and above, for thick, weak and rotation-dominated `K` and `max\|eps ds\|` in {1e-300, 1, 1e300}: the `n` and `n + 1` squaring methods evaluated directly agree with each other and with SciPy within `1e-14 2^m`, the dispatcher picks `n` bit for bit, `_plain_value` and `transfer_slab` agree; the `floor` rule recorded; the `max_squarings` refusal equal to the `floor` rule at budgets 0, 3 and 5 in float64 and float32 |
| `tests/test_transfer_length_derivative.py` | 27 | `d out / d ds` on four round-5 slabs (mpmath literals) under `jacfwd`, `jacrev` and `jit(jacrev)` within the bound of Section 12.8, which is itself below 1e-9 of the truth; 40 near-steady-state slabs against mpmath (skipped without it); `\|K S\| = 1e310` and sources at 1.7e308 against a NumPy oracle scaled by `2^-600` (1e-13); `grad` of a sum over `vmap` in a batched `ds`; the scaling of `_length_rate` at shifts -8, -1, 0, 1, 8, 400 and 500 around `2^512`, scaled and unscaled evaluations bit for bit equal |
| `tests/test_transfer_third_order.py` | 49 (24) | `d^3/ds^3` in `fff`, `rrr`, `frf` and `jit(rfr)` nestings on 6 random slabs against `K^2 Phi (eps - K S)` (1e-12 of `\|K\|^2 \|Phi\| (\|eps\| + \|K\| \|S\|)`); `d^3/dK^3` in the same nestings for mixed, rotation and absorbing `K` at `ds` 0.7 and 3.0 against three-level forward autodiff of the `jax.scipy.linalg.expm` reference (1e-12 of the largest entry; `slow`); reverse over two forward levels of a sum over `vmap` in `K` |
| `tests/test_docs_tables.py` | 14 | every Markdown table row of the README, the changelog and `docs/**/*.md` has the header's cell count; MyST splits a row at every unescaped pipe, also inside a code span, and drops the extra cells without a warning, which truncated nine rows of Sections 12.2 and 12.10 in 0.3.0 (their pipes are now escaped); a self-test on a row with a pipe in a code span |
| `tests/model/test_sed_example.py` | 9 (1) | the `--quick` example writes strict JSON, NPZ and CSV with consistent per-slot arrays; the plotted series contain no 60-entry vector; the figure's legends lie inside the figure and off the data axes; the example imports only public API and the direct oracle no package solver; the full example against the historical record (`slow`, below) |

Existing tests whose bit-identity semantics changed in 0.4.0 (their rows in
Section 12.10 describe 0.3.0): `test_transfer_derivatives.py` checks that
the rule leaves the value bit-identical to a compiled `expm_pade13`
reference, and asserts the accuracy of the same inputs in
`test_transfer_value_accuracy.py`; `test_transfer_higher_order.py` uses the
same reference; `test_transfer_scaling.py` compares at unit scale bit for
bit with the unscaled matrix and with the v0.2.0 value within `16 u`.

The slow test `test_example_full_against_historical` asserts against the
historical research run (package b39cf0c): 60/52/30/9 and 63 degrees of
freedom exactly; `chi2` and the withheld RMS and maximum within 1 %; the
top 16 singular values within 1e-3 relative; forward against direct below
1 % of `I`; grouped against ungrouped coefficients below 1e-12; lossless
grouping at most 1e-12; the Monte Carlo covariance diagonal within 0.06;
direct quadrature change below 2e-6 and basis refinement change below
3e-6 of `I`; the retained count unchanged under refinement; rescaling
invariance below 1e-12; the independent `F` within 1e-7; the two moment
routes within 1e-12. The numerical rank is checked to lie in 20..30 only
(its margin is 5.8 %). Measured values of the full run with both
environments are in `docs/guide/reconstruction.md`; the largest
differences from the historical run are 3.3e-13 in `chi2`, 2.7e-14
relative in the singular values and 1.1e-14 rad in the retained row space.
Individual combinations inside the equal-`s` pairs differ from the
historical ones by an in-cluster rotation (Section 10.1).

Runs on the final tree (2026-09-26, after the pre-release fixes; the four
suites ran concurrently; logs and junit files outside the repository):

```
-m "not slow", full suite   JAX 0.10.0: 4006 passed, 1661 deselected, 2 warnings in 2128.01s
                            JAX 0.10.2: 4004 passed, 2 skipped, 1661 deselected, 2 warnings in 2199.76s
-m slow, full suite         JAX 0.10.0: 1661 passed, 4006 deselected in 2440.31s
                            JAX 0.10.2: 1661 passed, 4006 deselected in 2452.45s
```

The slow run includes `test_example_full_against_historical` (24 s and
25 s). The manuscript benchmark values recorded as junit properties by
`test_benchmark.py` are unchanged from the 0.3.0 junit (the last digits
vary at about 1e-13 relative):

| property | 0.3.0 | JAX 0.10.0 | JAX 0.10.2 |
|---|---|---|---|
| maximum `finite_vs_saved_over_I` | 5.553951e-10 | 5.553953e-10 | 5.553989e-10 |
| `finite_vs_direct_over_I`, `L = 8`, `N = 2`, width 0.5 / 1.0 | 1.644172e-4 / 1.753102e-3 | same | same |
| `mixed_term_deletion_change`, width 0.5 / 1.0 | 1.024435e-3 / 4.090637e-3 | same | same |

The full example (`scripts/sed_reconstruction_example.py --historical`)
exits 0 in both environments: `chi2` differs from the historical value by
-2.1e-14 (JAX 0.10.0) and 3.3e-13 (0.10.2), the top 16 singular values by
2.0e-14 and 2.7e-14 relative, the retained row space by 1.1e-14 rad; the
grouped and ungrouped coefficients differ by 1.7e-15. Between the
environments `beta_hat` agrees to 1.1e-15, `K`, `Pi`, `Cov` and
`W_retained` to 7.2e-15 relative, `W_weak` to 3.6e-10 relative; the
numerical-null directions differ, as Section 10.1 allows. The files
`figures/sed_moment_reconstruction.*` were regenerated with JAX 0.10.0 on
the final tree; their provenance records version 0.4.0 and source hashes
equal to the final files.

Earlier runs, reported by the T-006 and T-007 engineers on intermediate
trees and superseded by the runs above:

```
-m "not slow", full suite   JAX 0.10.0: 1 failed, 3966 passed, 1660 deselected in 1861.84s
-m "not slow", full suite   JAX 0.10.2: 3965 passed, 2 skipped, 1660 deselected in 1928.59s
tests/model -m "not slow"   JAX 0.10.0: 2172 passed, 64 deselected in 1254.79s
tests/model -m "not slow"   JAX 0.10.2: 2172 passed, 64 deselected in 1322.43s
-m slow, transfer, AD-matrix, validation and distributed Faraday files
                            JAX 0.10.0: 1597 passed in 1230 s
                            JAX 0.10.2: 1597 passed in 1295 s
test_sed_example.py -m slow JAX 0.10.0: 1 passed in 21.22s; JAX 0.10.2: 1 passed in 22.54s
```

After the pre-release fixes of 2026-09-26 (estimator from the SVD's own
left vectors, pivot ties, slot threshold, the nested-`vmap` comparison),
on that tree:

```
tests/model, test_ad_transform_matrix_nested.py, test_docs_tables.py -m "not slow"
                            JAX 0.10.0: 2211 passed, 64 deselected in 1270.12s
                            JAX 0.10.2: 2211 passed, 64 deselected in 1333.24s
test_sed_example.py, test_combinations_recovery.py -m slow
                            JAX 0.10.0: 2 passed in 24.77s; JAX 0.10.2: 2 passed in 27.03s
```

The failure of the earlier JAX 0.10.0 run was
`tests/test_ad_transform_matrix_nested.py::test_nested_vmap_of_transfer_los_mixing_the_companion_route`:
it asserted that the scalar `C @ transfer_los(...)` under nested `vmap` is
byte-identical to the unbatched value, and two members differ by 1 ulp.
The `transfer_los` Stokes vectors are bit-identical for all four members;
XLA rounds the test's own contraction differently batched and unbatched.
The test now compares the Stokes vectors byte for byte and the scalar
within 2 ulp, and passes with JAX 0.10.0 and 0.10.2. The two skips are the mpmath tests. The two
warnings of every fast run are the NumPy overflow warnings of Section
12.10.

Documentation checks on the final tree (2026-09-26): `python -m sphinx -b
html -W --keep-going -E docs` exits 0 under Sphinx 9.1.0 (JAX 0.10.0
environment) and 8.2.3 (separate documentation environment). Because a
swallowed page raises no warning, the rendered structure was compared
with the source: for every `docs/*.md` and guide page, the headings of the
source with its `{include}` fragments resolved (outside code fences) equal
the `<h1>` to `<h6>` of the rendered article in both builds (DESIGN 37,
changelog 25, guide pages 1 to 9 each). A copy of the tree with one
DESIGN.md fence lengthened to four backticks also built with exit 0 and
rendered 20 of the 37 headings, which the comparison reports. The API
pages render one section per `automodule` (fit 9, model 13, core 16), and
every public module of the package has one. `tests/test_docs_fences.py`,
`tests/test_docs_tables.py`, `tests/model/test_docstrings.py`,
`tests/test_version.py`, `tests/model/test_version_provenance.py` and
`tests/model/test_certif_wording_fit.py` pass in both environments (192
tests each). `ruff check` and `black --check` over `syncmoments`, `tests`,
`scripts` and `docs/conf.py` pass. `python -m build` in a fresh Python 3.12
virtual environment, run on a copy of the tracked and untracked files,
builds `syncmoments-0.4.0.tar.gz` and `syncmoments-0.4.0-py3-none-any.whl`;
`twine check --strict` passes for both.
