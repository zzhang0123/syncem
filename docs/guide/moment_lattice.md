# Spectral bases and moment lattices

The top-level 0.8 interface pairs a `Population` with a `Lattice` and multiplies
the resulting moments by a reusable `SpectralBasis` to predict channel Stokes
spectra. The kernel, phase law, observing channels, and averaged laws define
the basis. The population supplies the physical electron column and any
resolved distribution laws.

## Building a basis and predicting

```python
import syncem as se

channels = se.Channels.log(0.2, 8.0, 16, unit="GHz", half_width=0.2)
population = se.paper.e1()
lattice = se.Lattice(gamma=se.paper.cells(order=2))

plan = se.plan(population, channels, lattice=lattice)
basis = se.spectral_basis(population, channels, lattice=lattice)
spectrum = basis.predict(population).to("Jy/sr")

print(plan)
print(spectrum.table())
```

### Inspecting lattice moments

`basis.moments(population)` returns the scaled lattice coefficients. Their
weighted order-zero sum equals the physical electron column inside the lattice
cells.

To refine the local Taylor order without rebuilding the population declaration,
use `lattice.with_order(...)` or `basis.with_order(...)`:

```python
spec_n4 = se.predict(population, channels, lattice=lattice.with_order(4))
```

## Multi-variable lattices

Cells can be placed on any traceable variable except azimuth, which uses
`AzimuthHarmonic()` or `AzimuthFourier(m_max)`. Multiple celled axes form
product cells in a `CellTable`:

```python
lat_gb = se.Lattice(
    gamma=se.Cells.log(300.0, 2.9626e6, 19, order=2),
    B=se.Cells.linear("2 uG", "8 uG", 3, order=1),
    order=2,
)
```

Use `lat_gb.index.select(gamma=(1e4, 1e5))` to select subsets of cells, or
`Lattice.from_cells` and `.refine(where=...)` for non-uniform local refinement.
Overlapping cell boxes raise an error.

## Direct integration checks and small-$x$ continuation

`basis.direct(population)` evaluates the channel spectrum on independent
quadrature panels. Pass `within="cells"` to restrict the integral to the
lattice cell boxes.

When the direct check runs:

- `representation` measures the lattice prediction minus the in-cell direct
  integral.
- `outside_lattice` records the signed emission of the omitted support outside
  the cells.
- If the check budget skips the direct comparison, `representation` stays
  `unbounded` in the error ledger.

### Small-$x$ asymptote in the continuum direct integral

For the continuum kernel, each frequency node is evaluated at the local
transverse field. When its synchrotron argument $x = \nu / \nu_c$ falls below
$x_{\text{tail}} = \min(x_{\min}, 10^{-9})$:

- The node takes the kernel value at $x_{\text{tail}}$ multiplied by
  $(x / x_{\text{tail}})^{1/3}$.
- The channel average retains the observing response and Faraday polarisation
  phase at each node's original frequency.
- Far below $x_{\text{tail}} = 10^{-9}$, the leading small-$x$ correction
  gives an estimated relative single-node intensity error near $8 \times 10^{-7}$
  against the continuum kernel.
- The error ledger leaves the integrated tail error `unbounded` and records
  `small_x:tail` whenever the integration support reaches the continuation.

## Saving and reusing a basis

```python
basis.save("e1_basis")
reloaded = se.SpectralBasis.load("e1_basis")
```

- `basis.save(path)` writes the numerical arrays and a versioned JSON manifest.
- `se.SpectralBasis.load(path)` restores the design matrix for compatible
  `Moments` objects and fits on the saved channels.
- Evaluating new channel rows requires a live verified averaged kernel.
  Population pairing and independent direct checks use the original population
  and phase declarations.

## Converting from `syncem.model` (v0.7.10)

`syncem.model` uses unit-normalised moments and unit-peak channels by default.
To interoperate with the 0.8 unit-area, physical-column convention:

- Use `SpectralBasis.from_single_reference(...)` to convert a single-reference
  harmonic basis.
- Supply the physical electron column when converting legacy normalised moments
  with `from_legacy_moments(..., column=...)`.

## Next steps

- Continue to [Fitting and inference](fitting.md) to estimate moments,
  parametric families, and non-negative cell weights.
- See [Two-regime spectra and fits](two_regime.md) for populations spanning
  both harmonic and continuum regimes.
