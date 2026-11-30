# Error ledger and honest defaults

SyncEM never silently turns an unchecked approximation into a zero error. Every
prediction and fit carries a typed `Ledger` whose terms record their numerical
value, kind, and reference model.

## Five error kinds

| Kind | Meaning |
| --- | --- |
| `bound` | Mathematical upper bound under the term's stated assumptions and declared inputs. |
| `measured` | Exact numerical difference against a stated reference for the supplied population (for example, lattice prediction minus direct quadrature on the same kernel). |
| `estimate` | Numerical indicator such as quadrature refinement or finite-sample probing. Not a proof of an upper bound. |
| `unbounded` | No value is established. Any missing or unchecked source of error stays `unbounded`, never zero. |
| `not_applicable` | The mechanism does not enter the current model (for example, `harmonic_truncation` for a pure continuum kernel). |

Each `ErrorTerm` also tracks whether it was supplied by the caller
(`declared=True`).

### Inspecting and combining terms

```python
spec = basis.predict(population)

spec.ledger["representation"]      # single ErrorTerm
spec.ledger.sum("measured")        # sum within one kind
spec.ledger.envelope()             # None if an absolute Stokes term is unbounded
```

- `ledger.envelope()` combines absolute Stokes-space terms. It returns
  `None` if one of those terms is `unbounded`. Otherwise it reports the
  caller-declared terms included in the sum.
- `ledger.allow(name, term, note=...)` records an explicit caller-supplied
  allowance for an assumption or physical discrepancy.

## Representation vs. omitted support

For a specified population evaluated on a `SpectralBasis`, the full-support
error `predict - direct` decomposes into two signed pieces computed against the
same physical kernel:

1. **`representation`**: difference between the lattice prediction and direct
   quadrature restricted to the cell boxes (`basis.direct(pop, within="cells")`).
2. **`outside_lattice`**: signed emission of the declared population outside
   the lattice boxes, evaluated by its own quadrature on the uncovered support.

Their sum equals the full-support difference `predict - direct`. If the direct
check budget skips the comparison, `representation` stays `unbounded`.

For a `FreeMoments` or `NonNegativeCells` fit, no true population density
exists to integrate directly, so `representation` is `unbounded` and
`basis.reference_cases` prints finite benchmark cases instead.

## Honest defaults and `strict=True`

Calling `se.predict` or `se.fit` with partial arguments applies documented
defaults so newcomers can run a model immediately without hidden assumptions:

- Applied population defaults appear in `result.defaults`. The printed plan
  marks the associated roles with `[default]`.
- Separate keywords in `se.Population(...)` are listed under the `"assumed"`
  independence row, with `Conditional` declarations named as exceptions.
- Passing `strict=True` to `se.plan` rejects omitted population roles that
  would otherwise receive a default.

## What SyncEM does not certify

Regardless of which interface you use, keep the following boundaries explicit:

- **Physical kernel error (`physical_kernel`)**: differences between the chosen
  kernel (vacuum helical orbit or ultra-relativistic continuum) and real plasma
  emission remain `unbounded` unless supplied by the caller.
- **Specified population laws (`specified:<variable>`)**: fixing a field,
  pitch, or screen distribution is an assumption, not a verified property of
  the sky. An acceptable $\chi^2$ does not confirm the specified laws.
- **Unconstrained moment directions**: discarded SVD combinations in a linear
  fit are set to zero by convention, not inferred to be zero.
- **Noise-only intervals**: parameter uncertainties from `se.fit` reflect
  measurement noise under the fitted basis and selected rank. UPRE rank
  selection does not guarantee nominal 68% coverage across all populations.
- **Small residuals**: a small spectral residual does not certify moment
  realisability, low truncation remainder, or unique recovery of the full
  population PDF.
