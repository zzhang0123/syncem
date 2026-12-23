# SyncEM design

For a guide to the public API, start with the
[architecture overview](../docs/design/architecture.md). The
[single-reference design](../docs/DESIGN.md) covers the earlier
`syncem.model` interface.

## Specifications

* **Spectral bases and inference.** The [0.8 overview](0.8/TOPLEVEL.md)
  introduces the model. The [0.8 specification](0.8/SPEC.md) (version 6)
  defines the contracts and records changes in its decision log.
  [Owner decisions](0.8/OWNER_DECISIONS.md) and the
  [native-code assessment](0.8/NATIVE.md) explain the design choices.
* **Two-regime spectra.** The [0.9 specification](0.9/SPEC.md) defines how
  the harmonic and continuum branches share the electron population.
  [Kernel switch measurements](0.9/MEASUREMENTS.md) give the reference
  calculations and reproduction commands.

## Experiments and historical records

The [prototype report](0.8/prototypes/RESULTS.md) records the experiments
that informed version 6. The [0.8 guide](0.8/README.md) lists the commands
for running them. The [v0.9.0 tag](https://github.com/zzhang0123/syncem/tree/v0.9.0/design/0.8/prototypes)
preserves the original logs and numerical outputs.

The [implementation reviews](https://github.com/zzhang0123/syncem/tree/v0.9.0/implementation-review)
describe the revisions named in each report. To reproduce the companion
paper, follow the [v0.9.0 study instructions](https://github.com/zzhang0123/syncem/blob/v0.9.0/studies/classical-models/README.md).
