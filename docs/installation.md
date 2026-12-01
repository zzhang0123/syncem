# Installation and verification

Python 3.12 is the tested runtime.

## Install from PyPI

```bash
python -m pip install syncem==0.9.0
```

Core dependencies installed automatically: JAX (`>=0.10,<0.11`), Equinox
(`>=0.13.7,<0.14`), NumPy (`>=2.3,<3`), and SciPy (`>=1.16,<2`). SciPy is
imported on demand for basis preparation, host-side high-order harmonics, and
fitting.

### Optional extras

| Extra | Command | Purpose |
| --- | --- | --- |
| `validation` | `pip install -e '.[validation]'` | `pytest`, `matplotlib`, and `scipy` for tests and diagnostic figures |
| `docs` | `pip install -e '.[docs]'` | Sphinx, MyST Parser, and the Furo theme |
| `dev` | `pip install -e '.[dev]'` | `black` and `ruff` |
| `mpmath` | `pip install mpmath` | Interval-arithmetic certificates, high-precision tests, and the paper study run |

## Float64 side effect

Importing `syncem` enables JAX 64-bit floating point (`jax_enable_x64 = True`)
globally because Bessel quadrature and likelihood sums require float64
precision. Import `syncem` once at the top of a driver script before creating
any JAX arrays.

## Running the test suite

From a Git checkout or unpacked source distribution:

```bash
python -m pip install -e '.[validation]'
python -m pytest tests -q
```

Running without installation is also supported via `PYTHONPATH=.`.

### Fast vs. slow tests

- **Default run** (`python -m pytest tests -q`): skips tests marked `slow`,
  including full paper replays.
- **Slow tests and paper replays**:
  ```bash
  python -m pytest tests -m slow
  ```
  Alternatively set `SYNCEM_RUN_SLOW=1`.
- **Two-regime and model replay suite**:
  ```bash
  python -m pytest -m slow tests/v090 tests/acceptance
  ```

Tests that inspect Git tags or optional study caches skip when those resources
are unavailable. Optional high-precision and interval tests skip when `mpmath`
is not installed.

### Diagnostic script runner

```bash
PYTHONPATH=. python scripts/run_all.py                 # pytest, diagnostics, figures
PYTHONPATH=. python scripts/run_all.py --no-figures    # pytest and diagnostics
```

Printed diagnostics are not pass/fail physics tests. The runner executes
`pytest` first and then reports script completion. Generated companion figures
are package demonstrations. The manuscript uses separate figure generators and
captions.

### Tested environments and test fixtures

SyncEM is tested in two reference environments:

1. JAX 0.10.0, Equinox 0.13.7, NumPy 2.3.5, SciPy 1.16.3, Matplotlib 3.10.8,
   and pytest 9.0.2.
2. JAX 0.10.2, Equinox 0.13.8, NumPy 2.5.3, and SciPy 1.18.1 without `mpmath`.

High-precision test references are stored as literals generated offline by
`scripts/reference_constants.py`. Benchmark tests use a verbatim, hash-checked
copy of the manuscript's reference implementation in `tests/model/reference`
together with compact inputs under `tests/acceptance/data`. They run without
the manuscript repository. Dependency ranges in `pyproject.toml` do not imply
that every intermediate version combination has been tested.

## Independent symbolic derivation

The repository's [`derivation/`](https://github.com/zzhang0123/syncem/blob/main/derivation/README.md)
directory contains Wolfram scripts that derive and check the helical orbit,
retarded radiation, absolute harmonic powers, and Stokes basis conventions from
the classical equations:

```bash
wolframscript -file derivation/verify.wls
```

The script compares the complex harmonic amplitudes against direct Fourier
integration of the electric field independently of the Python implementation.

## Paper reproduction

To run the two-regime model interactively, start with the
[paper preset example](guide/two_regime.md#paper-presets-predict-and-fit-on-physical-energy-cells).

The [v0.9.0 study directory](https://github.com/zzhang0123/syncem/tree/v0.9.0/studies/classical-models)
includes installation and run commands, scripts, inputs, results, and SHA-256 checksums.
Extract the [output archive](https://github.com/zzhang0123/syncem/releases/download/v0.9.0/classical-models-outputs-v0.9.0.tar.gz)
into that directory to obtain the numerical products and figures. The PyPI
source distribution bundles the study data required by the test suite.
