"""Spectral laws, free moments and electron families fitted over low and high bands and extrapolated up and down.

For the Sec. 6 statement on how the empirical spectral laws fit and extrapolate. Ensembles E1 (power-law
control), E2, E3 and E4-JP, at noise 1% and 0.01% of I_j on I, Q and U.

Channels. One logarithmic grid, fits_cmb_bands.FULL_CFG: 32 channels with centres 40^(k/20) GHz, k = 0..31
(1-304.2 GHz), channel response h_j = 0.2 nu_j. Bands, by zero-based channel index:
  * "1-40"     channels 0-20 (1-40 GHz), the fit channels of fits_extrap.py. Target 300 GHz.
  * "1-100"    channels 0-25 (1-100.6 GHz). Target 300 GHz.
  * "7.6-300"  channels 11-31 (7.61-304.2 GHz). Target 1 GHz. The band mirrors "1-40" in ln nu: 21 channels,
    edge ratio 40, and the target lies a factor 7.6 below its lower edge, as 300 GHz lies a factor 7.5 above 40 GHz.
The "1-40" fits use the columns, truth and law grid of fits_extrap.FIT_CFG itself, so that they reproduce
fits_extrap.py. The other bands use FULL_CFG, whose first 21 centres agree with FIT_CFG to 1e-12. Every fit is
evaluated on the 121 channels of extrap_curves.DENSE_CFG (1-300 GHz). Its first channel is 1 GHz and its last
is the 300 GHz prediction channel of fits_extrap.py.

Noise. N_REAL = 500 realisations, the standard normals of fits_cmb_bands.shared_noise: seed 20261112
(fits_extrap.SEED, with its array shape (500, 21, 3)) for channels 0-20 and seed 20261113 for channels 21-31.
They are shared by all ensembles, bands and models, so the bands of one realisation are subsets of one
32-channel data set. The noise sd is frac * I_j on I, Q and U. The laws use the I rows only.

Models.
  * s1, s3, logcubic, bmom3, bmom4: spectral_laws.py with pivot 1 GHz, weighted least squares on I, as in
    fits_extrap.py. bmom3c is bmom3 with its pivot at the geometric centre of the fitted band. bmom3 fixes
    omega_1 = 0 and is the only one of these families that depends on its pivot.
  * free: free moments, fits.LinearFit (whitened TSVD, UPRE rank) on I, Q, U through the N = 2 separable
    columns of cells 4-19 (gamma >= 1.28e3, fits_extrap.KEEP) in every band, so that one model is fitted in
    every band and the basis spans the truth at both targets (cells 1-3 give < 1e-13 of I_j over 1-300 GHz,
    omitted_cells). The high band does not constrain the low cells: cells 4-5 give < 1e-14 of I_j over
    7.6-300 GHz but 2-3% of I at 1 GHz (omitted_cells). The UPRE truncation leaves them, like every direction
    that a band does not constrain, at their minimum-norm values. A basis of cells 6-19 (fits_cmb.py, 10-300 GHz)
    would set them to zero by construction.
  * eLP, eSBPL: electron families through the full separable columns (all 19 cells), fitted to I, Q, U with
    baseline_models.fit_family and predicted as in fits_extrap.family_fit.
Metrics per ensemble, band, noise level and model (median and 16-84% over realisations):
  * target: |I_fit - I|/I at the target channel, and the same on every dense channel (rounded to 4 digits);
  * in-band: the largest |I_fit - I|/I over the fitted channels;
  * chi2: the in-band chi2, accepted when p >= 0.001 for dof = data - parameters (laws: n - k on I;
    families: 3n - k, free moments: 3n - R* on I, Q, U). A failed fit counts as not accepted;
  * flags: law fits at the slope-grid bound or failed (spectral_laws.fit edge_or_fail), family fits at a bound.
The errors are also given in units of I_PL, the power law fitted in ln I to the truth on the dense channels up
to 40 GHz (fits_mixture_forms.reference_law). These are the meaningful units for E4-JP above its cut-off, where
its intensity is 6.5e-4 of I_PL at 100 GHz and about 6e-12 of I_PL at 300 GHz.

Checks (the script stops when one fails):
  * "1-40", E2 and E3: the 300 GHz errors of every law, free-moment and family fit reproduce
    fits_extrap_products.npz realisation by realisation to REPRO_RTOL (the family chi2 too), and their 300 GHz
    median and 84th percentile reproduce fits_extrap_results.json (full runs only).
  * free, E2 and E3: the dense ratios I_fit/I reproduce fits_cmb_bands_products.npz, "1-100" on every dense
    channel to CB_RTOL and "1-40" at 300 GHz to fits_cmb_bands.EXTRAP_RTOL (there the columns come from FIT_CFG).
  * eLP and eSBPL, E2, "1-40" and "1-100": the dense ratios and chi2 reproduce fits_family_noise_products.npz.
  * free, E4-JP, "1-100": the dense ratios reproduce fits_mixture_forms_products.npz to CB_RTOL. "1-40" is
    recorded only (fits_mixture_forms.py uses the FULL_CFG columns there).
The check tolerances and their observed values are in the JSON (checks).

Execution. One process needs about 20 min for the four ensembles. The script computes one ensemble at a time
and saves it as cache/fits_law_bands/<E>.npz, tagged with the number of realisations and a compute key (the
sha256 of the source of the computing functions and dataclasses, of the band, noise, model and cell constants,
and of the imported study modules and lib files), so the work can be split over sequential runs: "--rows E1 E2"
computes those ensembles (unless a current part exists) and stops. A run without --rows computes the missing or
stale ensembles, then summarises, checks and writes the outputs. Changes to the summary, checks or this text
leave the parts current. A process stops when its peak RSS exceeds RSS_LIMIT. "--n-real n --out-dir DIR" is a
smoke test on the first n realisations, with every output in DIR and the realisation-by-realisation checks only.

Reads fits_extrap_products.npz, fits_extrap_results.json, fits_cmb_bands_products.npz,
fits_family_noise_products.npz and fits_mixture_forms_products.npz (checks). Writes fits_law_bands_results.json
and fits_law_bands_products.npz: the signed ratio I_fit/I of every realisation on the dense channels (float32),
and the target error, in-band errors, chi2, dof, flags and R* of every realisation, the channel centres, the
truth and I_PL.
Run: python fits_law_bands.py [--rows E1 E2 ...] [--n-real n --out-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import resource
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as chi2_dist

import fits as F  # first: puts lib/ on the path
import baseline_models as BM
import extrap_curves as EC
import fits_cmb_bands as CB
import fits_extrap as X
import fits_mixture_forms as MFF
import spectral_laws as SL
from config import PAPER

HERE = Path(__file__).resolve().parent
ROWS = ("E1", "E2", "E3", "E4-JP")
NOISE = (1e-2, 1e-4)
TAGS = tuple(f"{frac:g}" for frac in NOISE)
N_REAL = X.N_REAL
FULL_CFG, DENSE_CFG, FIT_CFG = CB.FULL_CFG, EC.DENSE_CFG, X.FIT_CFG
N_DENSE = DENSE_CFG.n_channels
BANDS = {"1-40": np.arange(0, 21), "1-100": np.arange(0, 26), "7.6-300": np.arange(11, 32)}
TARGET = {"1-40": N_DENSE - 1, "1-100": N_DENSE - 1, "7.6-300": 0}  # dense channel: 300 GHz, 300 GHz, 1 GHz
LAWS = ("s1", "s3", "logcubic", "bmom3", "bmom4")
LAW_MODELS = LAWS + ("bmom3c",)
FAMILIES = ("eLP", "eSBPL")
MODELS = LAW_MODELS + ("free",) + FAMILIES
P_ACCEPT = 1e-3
NU0_LAW = 1e9  # pivot of the laws (spectral_laws.channel_grid default)
DROP_CELLS = np.arange(0, 3 * X.FIRST_CELL)  # cells 1-3, not in fits_extrap.KEEP
ALT_CELLS = np.arange(3 * X.FIRST_CELL, 3 * 5)  # cells 4-5, which a cells 6-19 basis would omit
RSS_LIMIT = 8e9  # bytes (ru_maxrss is in bytes on macOS)
REPRO_RTOL, REPRO_ATOL = 1e-6, 1e-12
CB_RTOL = 1e-9
EXTRAP_PRODUCTS = HERE / "fits_extrap_products.npz"
EXTRAP_JSON = HERE / "fits_extrap_results.json"
CB_PRODUCTS = HERE / "fits_cmb_bands_products.npz"
FAMILY_PRODUCTS = HERE / "fits_family_noise_products.npz"
FORMS_PRODUCTS = HERE / "fits_mixture_forms_products.npz"
PART_DIR = HERE / "cache" / "fits_law_bands"
T0 = time.time()


@dataclass(frozen=True)
class Band:
    """Fitted channels of one band: truth, columns and channel quadrature (per ensemble where needed)."""

    name: str
    idx: np.ndarray  # channel indices in FULL_CFG (selects the noise)
    centres: np.ndarray  # (n,) Hz
    chan_nu: np.ndarray  # (n, T) Hz
    chan_w: np.ndarray  # (T,)
    full: np.ndarray  # (n, 3, 57) separable columns of all cells
    S: dict  # ensemble -> (n, 3) true I, Q, U
    a: dict  # ensemble -> (48,) true moments of cells 4-19

    @property
    def sep(self) -> np.ndarray:
        return self.full[:, :, X.KEEP]

    @property
    def pivot(self) -> float:
        return float(np.sqrt(self.centres[0] * self.centres[-1]))


@dataclass(frozen=True)
class Dense:
    """Evaluation channels (extrap_curves.DENSE_CFG) of one ensemble."""

    full: np.ndarray  # (121, 3, 57)
    S: np.ndarray  # (121, 3)
    ipl: np.ndarray  # (121,) I_PL

    @property
    def sep(self) -> np.ndarray:
        return self.full[:, :, X.KEEP]


# ----------------------------------------------------------------------------- inputs
def separable(cfg) -> np.ndarray:
    DI, DQ = F.B.derivative_spectra(cfg, F.N_ORDER)
    return F.B.separable_columns(cfg, DI, DQ)


def setup(rows) -> tuple[dict, dict, dict, dict]:
    """Bands, dense evaluation inputs, I_PL callables and omitted-cell shares for the given ensembles."""
    ens = F.E.reference_ensembles(PAPER)
    cols = {"fit": separable(FIT_CFG), "full": separable(FULL_CFG)}
    cfgs = {"fit": FIT_CFG, "full": FULL_CFG}
    truth = {k: {r: ens[r].direct(c, n=24) for r in rows} for k, c in cfgs.items()}
    mom = {k: {r: ens[r].moments(c, F.N_ORDER, n=24).ravel() for r in rows} for k, c in cfgs.items()}
    bands = {}
    for name, idx in BANDS.items():
        key = "fit" if name == "1-40" else "full"
        sel = np.arange(idx.size) if key == "fit" else idx
        bands[name] = Band(name=name, idx=idx, centres=cfgs[key].centres[sel], chan_nu=cfgs[key].chan_nu[sel],
                           chan_w=cfgs[key].chan_w, full=cols[key][sel],
                           S={r: truth[key][r][sel] for r in rows}, a={r: mom[key][r][X.KEEP] for r in rows})
    full_dense = separable(DENSE_CFG)
    nu_ghz = DENSE_CFG.centres / 1e9
    dense, ipl = {}, {}
    for r in rows:
        S_d = ens[r].direct(DENSE_CFG, n=24)
        ipl[r] = MFF.reference_law(nu_ghz, S_d[:, 0])
        dense[r] = Dense(full=full_dense, S=S_d, ipl=ipl[r](nu_ghz))
    return bands, dense, ipl, {r: omitted_cells(dense[r], mom["full"][r], bands["7.6-300"]) for r in rows}


def omitted_cells(dense: Dense, a_full: np.ndarray, high: Band) -> dict:
    """Share of cells 1-3 in I, Q, U over the dense channels, and of cells 4-5 at 1 GHz and in the high band."""
    drop = np.abs(F.B.predict(dense.full[:, :, DROP_CELLS], a_full[DROP_CELLS])) / dense.S[:, :1]
    alt = np.abs(F.B.predict(dense.full[:, :, ALT_CELLS], a_full[ALT_CELLS])[:, 0]) / dense.S[:, 0]
    in_high = (DENSE_CFG.centres >= high.centres[0] * (1 - 1e-9))
    return {"cells_1_3_max_over_I_dense": float(np.max(drop)),
            "cells_4_5_over_I_at_1GHz": float(alt[0]),
            "cells_4_5_max_over_I_dense_in_high_band": float(np.max(alt[in_high]))}


def check_channels() -> None:
    if not np.allclose(FULL_CFG.centres[:FIT_CFG.n_channels], FIT_CFG.centres, rtol=1e-12):
        raise SystemExit("the first 21 channels differ from the fit channels of fits_extrap.py")
    if not (DENSE_CFG.centres[0] == 1e9 and DENSE_CFG.centres[-1] == X.PRED_CFG.centres[-1]):
        raise SystemExit("the dense grid does not end on 1 GHz and the 300 GHz prediction channel")


def watchdog(label: str) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if rss > RSS_LIMIT:
        raise SystemExit(f"peak RSS {rss / 1e9:.2f} GB exceeds {RSS_LIMIT / 1e9:.0f} GB at {label}")


# ----------------------------------------------------------------------------- fits
def pack(I_band, I_dense, chi2, dof, flag, R, n_failed, S_band, dense: Dense, ipl_band) -> dict:
    """Per-realisation outputs of one model: signed dense ratio, in-band errors, chi2, dof, flags, R*."""
    n = len(chi2)
    return {"ratio": I_dense / dense.S[None, :, 0],
            "inband": np.max(np.abs(I_band / S_band[None, :, 0] - 1), axis=1),
            "inband_pl": np.max(np.abs(I_band - S_band[None, :, 0]) / ipl_band[None], axis=1),
            "chi2": chi2, "dof": np.broadcast_to(dof, (n,)).astype(float), "flag": flag,
            "R": np.full(n, np.nan) if R is None else R.astype(float), "n_failed": np.array(n_failed)}


def fit_law(model, band: Band, S, data, frac, dense: Dense, ipl_band) -> dict:
    """Weighted least squares of one law to I of every realisation; I on the fitted and dense channels."""
    law = "bmom3" if model == "bmom3c" else model
    nu0 = band.pivot if model == "bmom3c" else NU0_LAW
    g_band = SL.channel_grid(band.chan_nu, band.chan_w, nu0)
    g_dense = SL.channel_grid(DENSE_CFG.chan_nu, DENSE_CFG.chan_w, nu0)
    sig = frac * S[:, 0]
    n = len(data)
    I_band, I_dense = np.full((n, len(S)), np.nan), np.full((n, N_DENSE), np.nan)
    chi2, flag, failed = np.full(n, np.nan), np.zeros(n, bool), []
    for i, d in enumerate(data):
        try:
            res = SL.fit(law, g_band, d[:, 0], sig)
        except Exception as exc:  # a failed nonlinear fit is recorded (NaN, flagged), not hidden
            failed.append(repr(exc))
            flag[i] = True
            continue
        I_band[i] = SL.predict(law, res["params"], g_band)
        I_dense[i] = SL.predict(law, res["params"], g_dense)
        chi2[i], flag[i] = res["chi2"], res["edge_or_fail"]
    if failed:
        print(f"  {model}: {len(failed)} failed fits, first: {failed[0]}", flush=True)
    return pack(I_band, I_dense, chi2, len(S) - SL.n_params(law), flag, None, len(failed), S, dense, ipl_band)


def fit_free(row, band: Band, S, Z, frac, dense: Dense, ipl_band) -> dict:
    """UPRE free-moment fits (fits.LinearFit) of every realisation; I on the fitted and dense channels.

    fits.LinearFit reads the module globals F.CFG (noise level), F.FIT and F.HELD (row selection).
    """
    n_fit, n = len(S), len(Z)
    F.FIT, F.HELD = np.arange(n_fit), np.arange(n_fit, n_fit + N_DENSE)
    F.CFG = replace(PAPER, noise_frac=frac)
    try:
        lf = F.LinearFit(row, np.concatenate([band.sep, dense.sep]), np.concatenate([S, dense.S]), band.a[row])
        sc = lf.scan(lf.Sf[None, :] + Z.reshape(n, -1), np.repeat(lf.Sh[None, :], n, axis=0))
    finally:
        F.CFG = PAPER
    R = sc["R_star"]
    A = np.stack([lf.a_hat(sc["proj"][i], int(R[i])) for i in range(n)])
    chi2 = sc["chi2_fit"][np.arange(n), R - 1]
    return pack(A @ band.sep[:, 0, :].T, A @ dense.sep[:, 0, :].T, chi2, 3 * n_fit - R, np.zeros(n, bool), R, 0,
                S, dense, ipl_band)


def fit_fam(fam, band: Band, S, data, frac, dense: Dense, ipl_band) -> dict:
    """Electron-family fits of I, Q, U through all cells (as fits_extrap.family_fit, plus the bound flag)."""
    n_fit, n = len(S), len(data)
    rows_fit = band.full.reshape(-1, band.full.shape[-1])
    C_pred = np.concatenate([band.full, dense.full])
    sig = np.repeat(frac * S[:, 0], 3)
    I_band, I_dense = np.full((n, n_fit), np.nan), np.full((n, N_DENSE), np.nan)
    chi2, flag, failed = np.full(n, np.nan), np.zeros(n, bool), []
    for i, d in enumerate(data):
        try:
            res = BM.fit_family(fam, rows_fit, d.ravel(), sig)
        except Exception as exc:  # recorded, not hidden
            failed.append(repr(exc))
            flag[i] = True
            continue
        pred = F.B.predict(C_pred, res["params"][0] * BM.family_moments(fam, res["params"][1:]).ravel())
        I_band[i], I_dense[i] = pred[:n_fit, 0], pred[n_fit:, 0]
        chi2[i], flag[i] = res["chi2"], res["at_bound"]
    if failed:
        print(f"  {fam}: {len(failed)} failed fits, first: {failed[0]}", flush=True)
    return pack(I_band, I_dense, chi2, 3 * n_fit - BM.family_n_params(fam), flag, None, len(failed), S, dense,
                ipl_band)


def compute_row(row, bands, dense: Dense, ipl, Z_full) -> dict:
    """Every model, band and noise level of one ensemble."""
    out = {}
    for bname, band in bands.items():
        S, Z = band.S[row], Z_full[:, band.idx]
        ipl_band = ipl(band.centres / 1e9)
        for frac, tag in zip(NOISE, TAGS):
            data = S[None] + frac * S[None, :, :1] * Z
            t = time.time()
            for model in MODELS:
                if model in LAW_MODELS:
                    out[(bname, tag, model)] = fit_law(model, band, S, data, frac, dense, ipl_band)
                elif model == "free":
                    out[(bname, tag, model)] = fit_free(row, band, S, Z, frac, dense, ipl_band)
                else:
                    out[(bname, tag, model)] = fit_fam(model, band, S, data, frac, dense, ipl_band)
                watchdog(f"{row} {bname} {tag} {model}")
            med = {m: round(100 * float(np.nanmedian(np.abs(out[(bname, tag, m)]["ratio"][:, TARGET[bname]] - 1))),
                            3) for m in MODELS}
            print(row, bname, tag, f"{time.time() - t:.1f} s", "target median %", med, flush=True)
    return out


# ----------------------------------------------------------------------------- parts
def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


COMPUTE_SOURCES = ("Band", "Dense", "separable", "setup", "omitted_cells", "pack", "fit_law", "fit_free", "fit_fam",
                   "compute_row")
COMPUTE_MODULES = ("fits.py", "fits_extrap.py", "fits_cmb_bands.py", "extrap_curves.py", "spectral_laws.py",
                   "baseline_models.py", "fits_mixture_forms.py", "lib/kernels.py", "lib/config.py", "lib/basis.py",
                   "lib/ensembles.py")


def compute_key() -> str:
    """sha256 of everything that sets the per-realisation outputs of a part (see Execution in the docstring)."""
    h = hashlib.sha256()
    for name in COMPUTE_SOURCES:
        h.update(inspect.getsource(globals()[name]).encode())
    consts = {"bands": {b: idx.tolist() for b, idx in BANDS.items()}, "noise": list(NOISE), "models": list(MODELS),
              "nu0_law": NU0_LAW, "keep": X.KEEP.tolist(), "drop": DROP_CELLS.tolist(), "alt": ALT_CELLS.tolist(),
              "seed": X.SEED, "n_dense": N_DENSE}
    h.update(json.dumps(consts, sort_keys=True).encode())
    for f in COMPUTE_MODULES:
        h.update(file_sha(HERE / f).encode())
    return h.hexdigest()


def part_path(part_dir: Path, row: str) -> Path:
    return part_dir / f"{row}.npz"


def save_part(part_dir: Path, row, res, dense: Dense, bands, omitted, n_real, wall) -> None:
    part_dir.mkdir(parents=True, exist_ok=True)
    arrays = {f"{b}|{t}|{m}|{k}": v for (b, t, m), r in res.items() for k, v in r.items()}
    arrays.update({"truth_dense": dense.S, "ipl_dense": dense.ipl,
                   **{f"truth_band|{b}": band.S[row] for b, band in bands.items()}})
    meta = {"row": row, "compute_key": compute_key(), "script_sha256": file_sha(__file__), "n_real": n_real, "wall_s": wall, "omitted_cells": omitted,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    tmp = part_dir / f"{row}.tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    tmp.replace(part_path(part_dir, row))


def load_part(part_dir: Path, row, n_real):
    """The saved part of one ensemble, or None when it is missing or has another compute key or n_real."""
    path = part_path(part_dir, row)
    if not path.exists():
        return None
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    if meta["compute_key"] != compute_key() or meta["n_real"] != n_real:
        return None
    res = {}
    for key in z.files:
        if key.count("|") == 3:
            b, t, m, k = key.split("|")
            res.setdefault((b, t, m), {})[k] = z[key]
    extra = {k: z[k] for k in z.files if k.count("|") < 3 and k != "meta"}
    return {"meta": meta, "res": res, **extra}


# ----------------------------------------------------------------------------- summary
def mpp(x) -> list:
    """Median, 16th and 84th percentile (NaN-aware)."""
    x = np.asarray(x, float)
    return [float(np.nanmedian(x)), float(np.nanpercentile(x, 16)), float(np.nanpercentile(x, 84))]


def round4(x) -> list:
    return [float(f"{v:.4g}") for v in np.asarray(x, float)]


def summarise_model(r: dict, target: int, t_ipl: np.ndarray, model: str, with_ipl_curve: bool) -> dict:
    e = np.abs(r["ratio"] - 1)
    e_pl = e * t_ipl[None]
    crit = chi2_dist.isf(P_ACCEPT, r["dof"])
    out = {"target_dI_over_I_median_p16_p84": mpp(e[:, target]),
           "target_dI_over_IPL_median_p16_p84": mpp(e_pl[:, target]),
           "inband_max_dI_over_I_median_p16_p84": mpp(r["inband"]),
           "inband_max_dI_over_IPL_median_p16_p84": mpp(r["inband_pl"]),
           "chi2_median": float(np.nanmedian(r["chi2"])), "dof_median": float(np.median(r["dof"])),
           "frac_accepted_p001": float(np.mean(np.where(np.isfinite(r["chi2"]), r["chi2"] <= crit, False))),
           "n_failed": int(r["n_failed"]), "frac_flagged": float(np.mean(r["flag"])),
           "dense_dI_over_I": {"median": round4(np.nanmedian(e, axis=0)), "p16": round4(np.nanpercentile(e, 16, axis=0)),
                               "p84": round4(np.nanpercentile(e, 84, axis=0))}}
    if with_ipl_curve:
        out["dense_dI_over_IPL"] = {"median": round4(np.nanmedian(e_pl, axis=0)),
                                    "p16": round4(np.nanpercentile(e_pl, 16, axis=0)),
                                    "p84": round4(np.nanpercentile(e_pl, 84, axis=0))}
    if model == "free":
        out["R_star_median_p16_p84"] = mpp(r["R"])
    return out


def summarise(parts: dict) -> dict:
    summary = {}
    for row, part in parts.items():
        t_ipl = part["truth_dense"][:, 0] / part["ipl_dense"]
        for (b, t, m), r in part["res"].items():
            summary.setdefault(row, {}).setdefault(b, {}).setdefault(t, {})[m] = summarise_model(
                r, TARGET[b], t_ipl, m, with_ipl_curve=(row == "E4-JP"))
    return summary


def fmt(x: float) -> str:
    """A fraction as a percentage with three significant digits."""
    v = 100 * x
    return f"{v:.2e}" if v >= 1e4 else f"{v:.3g}"


def table(summary: dict, units: str = "I", rows=ROWS) -> str:
    key_t, key_b = f"target_dI_over_{units}_median_p16_p84", f"inband_max_dI_over_{units}_median_p16_p84"
    head = " | ".join(f"{b} -> {'1' if TARGET[b] == 0 else '300'} GHz" for b in BANDS)
    lines = [f"| E | noise | model | {head} |", "|---|---|---|" + "---|" * len(BANDS)]
    for row in rows:
        for tag in TAGS:
            for m in MODELS:
                cells = []
                for b in BANDS:
                    s = summary[row][b][tag][m]
                    med, lo, hi = s[key_t]
                    flag = f" f{s['frac_flagged']:.2f}" if s["frac_flagged"] > 0 else ""
                    cells.append(f"{fmt(med)} [{fmt(lo)}, {fmt(hi)}] / {fmt(s[key_b][0])} / "
                                 f"{s['frac_accepted_p001']:.2f}{flag}")
                lines.append(f"| {row} | {100 * float(tag):g}% | {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- checks
def rel_ok(mine, ref, rtol, atol=REPRO_ATOL) -> tuple[bool, float]:
    diff = np.abs(np.asarray(mine) - np.asarray(ref))
    scale = np.abs(ref)
    return bool(np.all(diff <= np.maximum(rtol * scale, atol))), float(np.max(diff / np.maximum(scale, 1e-300)))


def check_extrap(parts, n_real) -> dict:
    """"1-40", E2 and E3: 300 GHz errors (and family chi2) against fits_extrap.py."""
    z = np.load(EXTRAP_PRODUCTS)
    js = json.loads(EXTRAP_JSON.read_text())["summary"]
    out = {}
    for row in ("E2", "E3"):
        for tag in TAGS:
            for m in LAWS + ("free",) + FAMILIES:
                key = "basis" if m == "free" else m
                r = parts[row]["res"][("1-40", tag, m)]
                mine = np.abs(r["ratio"][:, -1] - 1)
                ok, d = rel_ok(mine, z[f"{row}_{tag}_{key}_err"][:n_real, -1, 0], REPRO_RTOL)
                rec = {"300GHz_err_max_rel_diff": d, "n_failed": int(r["n_failed"])}
                if m in FAMILIES:
                    ok_c, rec["chi2_max_rel_diff"] = rel_ok(r["chi2"], z[f"{row}_{tag}_{key}_chi2"][:n_real], REPRO_RTOL)
                    ok = ok and ok_c
                if n_real == N_REAL:
                    ref = js[tag][row][key]["dI_over_I"]
                    ok_j, rec["json_300GHz_median_p84_max_rel_diff"] = rel_ok(
                        [np.median(mine), np.percentile(mine, 84)], [ref["median"][-1], ref["p84"][-1]], REPRO_RTOL)
                    ok = ok and ok_j
                if not (ok and r["n_failed"] == 0):
                    raise SystemExit(f"1-40 {row} {tag} {m}: does not reproduce fits_extrap.py {rec}")
                out[f"{row}_{tag}_{m}"] = rec
    return out


def check_free_bands(parts, n_real) -> dict:
    """Free moments, E2 and E3, against fits_cmb_bands.py; E4-JP against fits_mixture_forms.py."""
    zc, zm = np.load(CB_PRODUCTS), np.load(FORMS_PRODUCTS)
    out = {}
    for row in ("E2", "E3"):
        for tag in TAGS:
            r100 = parts[row]["res"][("1-100", tag, "free")]["ratio"]
            ok100, d100 = rel_ok(r100, zc[f"{row}_1-100_{tag}_ratio"][:n_real], CB_RTOL)
            r40 = parts[row]["res"][("1-40", tag, "free")]["ratio"][:, -1]
            ok40, d40 = rel_ok(np.abs(r40 - 1), np.abs(zc[f"{row}_1-40_{tag}_ratio"][:n_real, -1] - 1), CB.EXTRAP_RTOL)
            out[f"{row}_{tag}"] = {"1-100_dense_ratio_max_rel_diff": d100, "1-40_300GHz_err_max_rel_diff": d40}
            if not (ok100 and ok40):
                raise SystemExit(f"free {row} {tag}: does not reproduce fits_cmb_bands.py {out[f'{row}_{tag}']}")
    for tag in TAGS:
        rec = {}
        for band in ("1-100", "1-40"):
            ok, rec[f"{band}_dense_ratio_max_rel_diff"] = rel_ok(
                parts["E4-JP"]["res"][(band, tag, "free")]["ratio"], zm[f"E4-JP_free_{band}_{tag}_ratio"][:n_real], CB_RTOL)
            if band == "1-100" and not ok:
                raise SystemExit(f"free E4-JP 1-100 {tag}: does not reproduce fits_mixture_forms.py {rec}")
        out[f"E4-JP_{tag}"] = {**rec, "note": "1-40 recorded only: fits_mixture_forms.py uses the FULL_CFG columns"}
    return out


def check_families(parts, n_real) -> dict:
    """eLP and eSBPL, E2, both low bands, against fits_family_noise.py."""
    z = np.load(FAMILY_PRODUCTS)
    out = {}
    for band in ("1-40", "1-100"):
        for tag in TAGS:
            for fam in FAMILIES:
                r = parts["E2"]["res"][(band, tag, fam)]
                ok_r, d_r = rel_ok(r["ratio"], z[f"E2_{band}_{fam}_{tag}_ratio"][:n_real], REPRO_RTOL)
                ok_c, d_c = rel_ok(r["chi2"], z[f"E2_{band}_{fam}_{tag}_chi2"][:n_real], REPRO_RTOL)
                out[f"E2_{band}_{tag}_{fam}"] = {"dense_ratio_max_rel_diff": d_r, "chi2_max_rel_diff": d_c}
                if not (ok_r and ok_c):
                    raise SystemExit(f"{fam} E2 {band} {tag}: does not reproduce fits_family_noise.py")
    return out


# ----------------------------------------------------------------------------- outputs
def products(parts) -> dict:
    out = {"centres_dense": DENSE_CFG.centres, "centres_full": FULL_CFG.centres,
           **{f"band_channels_{b}": idx for b, idx in BANDS.items()}}
    for row, part in parts.items():
        out[f"truth_{row}"], out[f"ipl_{row}"] = part["truth_dense"], part["ipl_dense"]
        for (b, t, m), r in part["res"].items():
            k = f"{row}_{b}_{t}_{m}"
            out[f"{k}_ratio"] = r["ratio"].astype(np.float32)
            out[f"{k}_target_err"] = np.abs(r["ratio"][:, TARGET[b]] - 1)
            for f in ("inband", "inband_pl", "chi2", "dof", "flag", "R"):
                out[f"{k}_{f}"] = r[f]
    return out


def config_block() -> dict:
    return {"full_config": FULL_CFG.describe(), "dense_config": DENSE_CFG.describe(),
            "bands": {b: {"channels_zero_based": [int(idx[0]), int(idx[-1])], "n_channels": int(idx.size),
                          "lo_GHz": float(FULL_CFG.centres[idx[0]] / 1e9), "hi_GHz": float(FULL_CFG.centres[idx[-1]] / 1e9),
                          "target_GHz": float(DENSE_CFG.centres[TARGET[b]] / 1e9),
                          "bmom3c_pivot_GHz": float(np.sqrt(FULL_CFG.centres[idx[0]] * FULL_CFG.centres[idx[-1]]) / 1e9)}
                      for b, idx in BANDS.items()},
            "retained_cells_free": {"first_zero_based": X.FIRST_CELL, "gamma_lo": float(PAPER.edges[X.FIRST_CELL]),
                                    "n_energy_columns": int(X.KEEP.size)},
            "law_pivot_GHz": NU0_LAW / 1e9, "p_accept": P_ACCEPT, "rss_limit_bytes": RSS_LIMIT}


def assemble(parts, n_real, out_dir: Path) -> None:
    summary = summarise(parts)
    checks = {"tolerances": {"REPRO_RTOL": REPRO_RTOL, "REPRO_ATOL": REPRO_ATOL, "CB_RTOL": CB_RTOL,
                             "fits_cmb_bands.EXTRAP_RTOL": CB.EXTRAP_RTOL},
              "fits_extrap": check_extrap(parts, n_real), "free_bands": check_free_bands(parts, n_real),
              "family_noise": check_families(parts, n_real)}
    np.savez(out_dir / "fits_law_bands_products.npz", **products(parts))
    metas = {r: p["meta"] for r, p in parts.items()}
    inputs = [HERE / f for f in ("fits.py", "fits_extrap.py", "fits_cmb_bands.py", "extrap_curves.py",
                                 "spectral_laws.py", "baseline_models.py", "fits_mixture_forms.py")]
    inputs += [EXTRAP_PRODUCTS, EXTRAP_JSON, CB_PRODUCTS, FAMILY_PRODUCTS, FORMS_PRODUCTS]
    F.write_json(out_dir / "fits_law_bands_results.json", {
        "description": __doc__, "rows": list(ROWS), "noise_fracs": list(NOISE), "models": list(MODELS),
        "n_real": n_real, "seeds": {"channels_0_20": X.SEED, "channels_21_31": X.SEED + 1},
        **config_block(), "omitted_cells": {r: m["omitted_cells"] for r, m in metas.items()},
        "checks": checks, "summary": summary,
        "parts": {r: {k: m[k] for k in ("wall_s", "peak_rss_bytes", "finished", "compute_key", "script_sha256")}
                  for r, m in metas.items()},
        "compute_wall_s_sum_of_parts": float(sum(m["wall_s"] for m in metas.values())),
        "provenance": F.provenance(__file__, T0, inputs=inputs)})
    print(table(summary))
    print("\nE4-JP in units of I_PL\n" + table(summary, "IPL", rows=("E4-JP",)))
    print("checks", json.dumps(checks)[:2000])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", nargs="+", choices=ROWS, help="compute these ensembles and stop")
    ap.add_argument("--n-real", type=int, default=N_REAL)
    ap.add_argument("--out-dir", type=Path, default=None, help="required with --n-real < 500")
    args = ap.parse_args()
    if args.n_real != N_REAL and args.out_dir is None:
        raise SystemExit("a smoke test (--n-real < 500) needs --out-dir")
    out_dir = args.out_dir or HERE
    part_dir = (out_dir / "parts") if args.out_dir else PART_DIR
    check_channels()
    rows = args.rows or ROWS
    todo = [r for r in rows if load_part(part_dir, r, args.n_real) is None]
    if todo:
        t = time.time()
        bands, dense, ipl, omitted = setup(todo)
        print("setup", round(time.time() - t, 1), "s, computing", todo, flush=True)
        Z_full = CB.shared_noise()[:args.n_real]
        for row in todo:
            t = time.time()
            res = compute_row(row, bands, dense[row], ipl[row], Z_full)
            save_part(part_dir, row, res, dense[row], bands, omitted[row], args.n_real, time.time() - t)
            print(row, "saved", round(time.time() - t, 1), "s", flush=True)
    if args.rows:
        return
    assemble({r: load_part(part_dir, r, args.n_real) for r in ROWS}, args.n_real, out_dir)
    print("done", round(time.time() - T0, 1), "s, peak RSS",
          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), "GB")


if __name__ == "__main__":
    main()
