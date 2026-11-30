# Architecture and data model

SyncEM models channel-integrated synchrotron Stokes spectra as a linear
functional of an electron population measure:

$$
X_j = N_{\mathrm{src}} \left\langle e^{i s_X \phi} K_{X,j}(\gamma, B, \mu, \eta, \text{depth}) \right\rangle
$$

where the spin weight is $s_X = 0$ for Stokes $I$ and $V$, and $s_X = 2$ for
complex linear polarisation $P = Q + iU$.

## Resolved vs. averaged variables

Every SyncEM configuration makes one choice per physical variable
(`gamma`, `B`, `mu`, `eta`, `phi`, `depth`):

- **Resolved variable**: placed on a `Lattice` (cells with local polynomials,
  Legendre degrees, azimuth harmonics, or point masses). Pairing the lattice
  with the population produces **moments**.
- **Averaged variable**: not on the lattice. The kernel is integrated against a
  specified distribution of that variable, folding its statistics into the
  **spectral basis columns**.

The manuscript's ensembles (`E1` through `E6`, `E1M`, `E4-KP`) and custom
user models differ only in which variables are resolved, which are averaged,
and what conditional dependencies link them.

## Three-layer normal form

Every forward evaluation and spectral fit compiles to the same normal form:

$$
d = \tilde{X}(\theta_b)\, S\, L(\theta)\, c
$$

```text
Layer 1  Base model      Kernel + PhaseLaw + Channels
                         Defines per-emitter channel response g_Xj(x)

Layer 2  Spectral basis  Lattice (resolved variables) + averaged distributions
                         Produces SpectralBasis X~ and exact 0/1 ColumnMap S
                         (expensive, cached, reusable across populations/fits)

Layer 3  Population      Population (fixed, conditional, Free, FreeMoments,
                         NonNegativeCells, Samples, Ray, Moments)
                         Produces moment vector a = L(theta) c  (cheap)
                         Forward: d = X~ S a
                         Fit:     min || W (X~(theta_b) S L(theta) c - d) ||^2
```

| Symbol | Object | Meaning |
| --- | --- | --- |
| $\tilde{X}$ | `SpectralBasis` | Basis spectra built from derivatives, projections, or values of the averaged kernel on each cell. |
| $S$ | `ColumnMap` | Exact 0/1 selection and summation from lattice rows to basis columns (parity masks, beaming pairs, unused rows). |
| $L(\theta) c$ | Moment map | Maps linear unknowns $c$ and nonlinear family parameters $\theta$ to lattice moments $a$. |
| $\theta_b$ | Basis parameters | Free parameters belonging to an averaged distribution, which require updating $\tilde{X}$. |

## Lattice representations

A `Lattice` assigns a representation to each resolved variable. Multiple
celled variables form product cells in a `CellTable`, with local Taylor
exponents satisfying per-variable caps $r_v \le N_v$ and a total-degree cap
over non-depth variables.

| Representation | Constructor | Variables | Basis columns |
| --- | --- | --- | --- |
| Local cell polynomials | `se.Cells.log(...)`, `se.Cells.linear(...)` | Positive, real, or cosine | $(1/r!)\,\partial_u^r$ of the averaged kernel at each cell reference |
| Legendre degrees | `se.Legendre(L)` | Cosines ($\mu$, $\eta$) | Legendre projection with factor $(2l+1)/2$ |
| Exact azimuth harmonic | `se.AzimuthHarmonic()` | Azimuth ($\phi$) | Exact spin-0 ($I, V$) and spin-2 ($P$) split with no truncation |
| Azimuth Fourier modes | `se.AzimuthFourier(m_max)` | Azimuth ($\phi$) | Modes $e^{ik\phi}$ for laws conditioned on $\phi$ |
| Non-negative cell weights | `se.NonNegativeCells(point_masses=...)` | Celled variables (population side) | Unchanged basis with $a = M w$, $w \ge 0$ |

## Population declarations

Each keyword passed to `se.Population(*blocks, symmetries=(), **factors)` names
a kernel variable. Separate keywords declare independent variables unless one
is defined as a `Conditional` function of another. A positional block declares
a joint distribution or joint free-moment group.

| Pattern | Example | Estimator in `se.fit` |
| --- | --- | --- |
| Fixed scalar | `B="5 uG"`, `eta=0.5` | Fixed (not fitted) |
| Specified law | `B=se.Uniform(4, 6, unit="uG")` | Averaged into basis or paired on lattice |
| Conditional law | `gamma=se.Conditional(fn, units={"B": "G"})` | Nested quadrature or contracted parent basis |
| Parametric family | `gamma=se.BrokenPowerLaw(index1=se.Free(...))` | Separable bounded nonlinear least squares |
| Free moments (1D or joint) | `gamma=se.FreeMoments()` or `se.FreeMoments("gamma", "B")` | Linear whitened SVD with rank selection (`se.UPRE()`) |
| Two unknown groups | `gamma=se.FreeMoments(), phi=se.FreeMoments()` | Bilinear variable projection |
| Non-negative cells | `gamma=se.NonNegativeCells(point_masses=17)` | Non-negative least squares with UPRE penalty |
| Multi-zone sum | `zone_a + zone_b` | Adds moments (or forms `BasisSum` if averaged laws differ) |
| Empirical inputs | `se.Samples(...)`, `se.Ray(...)`, `se.Moments(...)` | Weighted sums per cell or direct ray quadrature |

## Units and interface generations

### Physical unit conventions (0.8 / 0.9)

| Quantity | Default / canonical unit | Common accepted input units |
| --- | --- | --- |
| Frequency $\nu$, $\nu_c$ | Hz | `"Hz"`, `"MHz"`, `"GHz"` |
| Magnetic field $B$ | Gauss (`"G"`) | `"G"`, `"mG"`, `"uG"`, `"nG"` |
| Faraday depth | $\text{rad/m}^2$ | scalar in $\text{rad/m}^2$ |
| Angles ($\phi$, $\alpha$, $\theta$) | radians (`"rad"`) | `"rad"`, `"deg"` |
| Electron column | $\text{cm}^{-2}$ | physical column on energy law |
| Spectral output | CGS (`"cgs"`, $\text{erg}\,\text{s}^{-1}\,\text{cm}^{-2}\,\text{Hz}^{-1}\,\text{sr}^{-1}$) | `.to("Jy/sr")`, `.to("MJy/sr")`, `.to("K_RJ")`, `.to("K_CMB")`, `.to("cgs")` |

### Comparing 0.8/0.9 and v0.7.10

SyncEM preserves two distinct convention sets:

| Convention | Top-level `syncem` (0.8 / 0.9) | Legacy `syncem.model` (v0.7.10) |
| --- | --- | --- |
| Moment normalisation | Physical electron column in $\text{cm}^{-2}$ | Unit zeroth moment with separate source amplitude |
| Channel normalisation | Unit-area passband response ($\int R_j(\nu)\,d\nu = 1$) | Unit-peak passband response by default |
| Spectral output | `Spectrum` with explicit unit conversion (`.to("Jy/sr")`, `"cgs"`) | Per-electron Stokes scaled by `amplitude` |
| Two-regime switch | `RegimeBasis` joins harmonic ($\gamma < 300$) and continuum ($\gamma \ge 300$) | Single kernel per basis |

Use `SpectralBasis.from_single_reference` and
`from_legacy_moments(..., column=...)` to convert between the two conventions
when maintaining v0.7.10 workflows.
