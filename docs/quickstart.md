# Quickstart

This walkthrough builds a forward synchrotron prediction, inspects its error
ledger, and runs three kinds of spectral fits on the same spectral basis.

## 1. Forward prediction with defaults

Declare a physical `Population` and pass a list of channel frequencies with
units to `se.predict`:

```python
import syncem as se

pop = se.Population(
    gamma=se.PowerLaw(2.6, lo=300.0, hi=1e5),
    B="5 uG",
    phi=se.AzimuthFactor(0.4),
    depth=se.GaussianScreen(mean=8.0, sigma=0.5),
)
frequencies = ([0.408, 1.4, 2.3, 4.8, 23.0], "GHz")
spec = se.predict(pop, frequencies, check=False)
print(spec.table())
print(se.plan(pop, frequencies))
```

A frequency-and-unit pair selects monochromatic channels. Use `Channels.at`
with `half_width` to specify a finite band. The prediction skips the direct
comparison with `check=False` and defaults to isotropic pitch and viewing
angles. The plan marks those roles with `[default]` and `spec.defaults` names
their values. Calling
`se.plan(pop, frequencies, strict=True)` rejects omitted population roles.

## 2. Explicit channels, lattice, and reusable basis

For repeated predictions or fitting, build the `SpectralBasis` once and reuse
it. The example below uses the manuscript's `E1` power-law population and 19
log-spaced energy cells:

```python
import syncem as se

channels = se.Channels.log(0.2, 8.0, 16, unit="GHz", half_width=0.2)
population = se.paper.e1()
lattice = se.Lattice(gamma=se.paper.cells(order=2))

plan = se.plan(population, channels, lattice=lattice)
print(plan)

basis = se.spectral_basis(population, channels, lattice=lattice)
spectrum = basis.predict(population, check=False).to("Jy/sr")
print(spectrum.table())
```

Key attributes of the returned `Spectrum`:

- `spectrum.I`, `spectrum.Q`, `spectrum.U`, `spectrum.V` give the Stokes arrays in
  `spectrum.unit` when present. The default continuum spectrum contains
  I, Q, and U, so `spectrum.V` is `None`.
- `spectrum.ledger` records error terms and their kinds. Pass `check=True`
  to request direct comparisons for `representation` and `outside_lattice`.
- `basis.direct(population)` evaluates quadrature over the population.

## 3. Fit observations with free moments

Construct a `StokesData` object, optionally withholding validation channels
with `.withhold(...)`, replace the unknown variable with `se.FreeMoments()`,
and call `se.fit`:

```python
data = se.StokesData(
    channels,
    I=spectrum.I,
    Q=spectrum.Q,
    U=spectrum.U,
    unit=spectrum.unit,
    sigma=0.01 * spectrum.I[:, None],
).withhold([1, 5, 9, 13])

unknown = population.replace(gamma=se.FreeMoments())
fit_free = se.fit(unknown, data, basis=basis)
print(fit_free)

extrap = fit_free.predict(se.Channels.at([15.0], unit="GHz", half_width=0.2))
print(extrap.I, extrap.sigma, extrap.unconstrained)
```

`fit_free` selects the retained moment combinations using UPRE by default.
Withheld channels stay out of both parameter estimation and rank selection.
`extrap.unconstrained` measures how much the extrapolated channel row lies
outside the retained combinations.

## 4. Swap the statistical model and compare fits

Because the spectral basis depends only on the kernel, channels, lattice, and
averaged laws, you can switch between free moments, parametric families, and
non-negative cells by replacing a single slot on the population:

```python
sbpl = se.BrokenPowerLaw(
    index1=se.Free(2.0, bounds=(0.0, 7.0)),
    index2=se.Free(3.2, bounds=(0.0, 7.0)),
    gamma_break=se.Free(7800.0, bounds=(100.0, 3e5), log=True),
    smoothness=2.0,
    lo=300.0,
    hi=2.9626e6,
)

fit_family = se.fit(population.replace(gamma=sbpl), data, basis=basis)
fit_nn = se.fit(
    population.replace(gamma=se.NonNegativeCells(point_masses=17)),
    data,
    basis=basis,
)

print(se.compare(fit_free, fit_family, fit_nn))
```

## Next steps

- Read [Architecture and data model](concepts/architecture.md) to see how
  kernels, lattices, and populations compose.
- Read [Error ledger and defaults](concepts/error_ledger.md) to interpret
  `bound`, `measured`, `estimate`, and `unbounded` terms.
- See [Spectral bases and moment lattices](guide/moment_lattice.md) and
  [Fitting and inference](guide/fitting.md) for complete task guides.
