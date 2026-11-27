"""Which electrons emit at which frequency: the contribution of each energy to a channel intensity, for the
bottom row of the extrapolation figure (`fig: cmb extrapolation`, panels j-l, fig_extrapolation_positive.py
--contributions).

For an ensemble with electron density n(gamma) the contribution per unit ln gamma to the intensity I_j of
channel j is
    c_j(gamma) = gamma n(gamma) Kbar_I,j(gamma) / I_j,   int c_j d ln gamma = 1,
with Kbar_I,j the continuum channel kernel of lib/basis.kbar: field strength U[4, 6] muG, field cosine
eta ~ U[-1/2, 1/2], isotropic pitch angles, and the channel response rho_1 of half-width h_j = 0.2 nu_j of
the extrapolation tests (a single channel centred on each frequency, the response of the 121 evaluation
channels of extrap_curves.DENSE_CFG). The intensity is independent of the Faraday screen. I_j is the direct
channel spectrum of lib/ensembles (Gauss-Legendre panels split at the cell edges, Gauss-Jacobi on the
cut-off panel of E4-JP, 24 nodes per panel).

Ensembles E2, E3 and E4-JP (lib/ensembles.reference_ensembles); frequencies DRAWN_GHZ (curves and numbers;
the figure draws 5, 50 and 300 GHz, CONTRIB_GHZ of fig_extrapolation_positive.py) and EXTRA_GHZ (results JSON
only: the band edges 1, 40 and 100 GHz and 10 GHz). The grid is uniform in
ln gamma over the study range [300, 2.96e6] (N_UNIFORM points) with N_CUT extra points clustered
geometrically towards the E4-JP cut-off gamma_c from below, where its 150-300 GHz contributions are
narrow peaks a few per cent of gamma_c wide that end at gamma_c as (1 - gamma/gamma_c)^0.6.
The gamma values hold for the field of PAPER (B ~ U[4, 6] muG). A common rescaling of field strength and
electron energy that leaves the spectrum unchanged moves every gamma value by the same factor (gamma scales as
<B_perp>^(-1/2) at fixed frequency) and leaves the fractions and overlap coefficients below unchanged.

Checks (results JSON, "checks"):
  * normalisation: |int c_j d ln gamma - 1| (trapezoid on the grid) for every ensemble and frequency,
    against NORM_TOL = 1e-3; the script stops if one exceeds it. The direct spectrum is also recomputed
    with 48 nodes per panel, and at 1 and 300 GHz compared with the truth of
    fits_positive_ridge_products.npz (the same channels).
  * peak position: the grid maximum gamma_peak of c_j against gamma_0.29 = [nu_j / (0.29 a_B)]^(1/2), the
    peak of F(x) (x = nu/(a_B gamma^2), a_B = 3 e <B_perp> / (4 pi m_e c) at the mean <B_perp>), and against
    the peak of gamma^(1-p) F(x) for the local slope p = -dln n/dln gamma at gamma_peak, the maximum of
    x^((p-1)/2) F(x). The second is the expected peak for a power law of slope p, the first that for p = 1.
    Both are rough (they ignore the field, inclination and channel averages) and fail by construction
    where the E4-JP cut-off sets the peak. These cells are flagged peak_within_10pct_of_gamma_c, and their
    p_local, x_star, gamma_at_x_star and ratio_to_x_star are null. Elsewhere the search for the maximum of
    x^((p-1)/2) F(x) is bounded at x = 30.
Overlap numbers (results JSON, "overlap"): per ensemble and frequency the peak and the 16, 50 and 84%
points of the cumulative contribution; the fractions of each intensity from electrons above gamma_84 at
5 GHz and from those inside the central 68% of the 300 GHz contribution; the overlap coefficients
int min(c_a, c_b) d ln gamma; and for E4-JP the fractions from within 1, 2, 5 and 10% of gamma_c.

Writes contributions_results.json and contributions_curves.npz (ln_gamma, gamma, and c_<E>_<nu>GHz for
every ensemble and frequency, normalised to unit integral). fig_extrapolation_positive.py reads the npz
through load(). Run: python contributions.py
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
import basis as B  # noqa: E402
import kernels as K  # noqa: E402
from config import PAPER  # noqa: E402
from ensembles import reference_ensembles  # noqa: E402
from provenance import provenance, relative, sha256, write_json  # noqa: E402

T0 = time.time()
ROWS = ("E2", "E3", "E4-JP")
DRAWN_GHZ = (5, 50, 150, 300)
EXTRA_GHZ = (1, 10, 40, 100)
N_UNIFORM = 12001  # ln-gamma spacing 7.7e-4 over [300, 2.96e6]
N_CUT, CUT_T = 1200, (1e-9, 0.3)  # points at ln gamma_c - t, t geometric over CUT_T
N_NODES = 24  # nodes per panel of the direct spectrum (lib/ensembles default); doubled in the check
NORM_TOL = 1e-3
X_PEAK_F = 0.29  # maximum of F(x) = x int_x^inf K_5/3
JP_SLIVERS = (0.01, 0.02, 0.05, 0.1)  # fractions of gamma_c below the cut-off
CURVES = HERE / "contributions_curves.npz"
RESULTS = HERE / "contributions_results.json"
TRUTH = HERE / "fits_positive_ridge_products.npz"  # truth on the 121 channels of the figure


def channel(nu_ghz: float):
    """Config with one channel centred on nu_ghz, response rho_1 of half-width 0.2 nu (PAPER statistics)."""
    return replace(PAPER, nu_lo=nu_ghz * 1e9, nu_hi=nu_ghz * 1e9, n_channels=1)


def ln_gamma_grid(gamma_c: float) -> np.ndarray:
    """Uniform ln-gamma grid over the study range plus points clustered below ln gamma_c (sorted, unique)."""
    u = np.linspace(np.log(PAPER.gamma_lo), np.log(PAPER.gamma_hi), N_UNIFORM)
    uc = np.log(gamma_c)
    cut = uc - np.geomspace(*CUT_T, N_CUT)
    return np.unique(np.concatenate([u, cut, [uc]]))


def kernels_on_grid(u: np.ndarray, freqs) -> dict:
    """Kbar_I(gamma) on the grid for each frequency (erg s^-1 Hz^-1 sr^-1 per electron)."""
    table = B.get_table(PAPER)
    return {nu: B.kbar(channel(nu), np.exp(u), order=0, table=table)[0][0, :, 0] for nu in freqs}


def trapz(y: np.ndarray, u: np.ndarray) -> float:
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(u)))


def cumulative(y: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(u))])


def contributions(ens, u: np.ndarray, kbar: dict) -> tuple[dict, dict]:
    """c_j on the grid (unit integral) and the normalisation record per frequency."""
    g = np.exp(u)
    weight = g * ens.density(g)
    curves, checks = {}, {}
    for nu, k in kbar.items():
        cfg = channel(nu)
        i_direct = float(ens.direct(cfg, n=N_NODES)[0, 0])
        i_double = float(ens.direct(cfg, n=2 * N_NODES)[0, 0])
        c = weight * k / i_direct
        integral = trapz(c, u)
        checks[f"{nu}GHz"] = {"I_direct": i_direct, "integral_minus_1": integral - 1.0,
                              "direct_48_nodes_rel_change": i_double / i_direct - 1.0}
        curves[nu] = c / integral  # unit integral on the grid; the change is integral_minus_1
    return curves, checks


def quantiles(c: np.ndarray, u: np.ndarray, probs=(0.16, 0.5, 0.84)) -> list[float]:
    cdf = cumulative(c, u)
    return [float(np.exp(np.interp(p * cdf[-1], cdf, u))) for p in probs]


def above(c: np.ndarray, u: np.ndarray, gamma: float) -> float:
    """Fraction of the contribution from electrons above gamma."""
    cdf = cumulative(c, u)
    return float(1.0 - np.interp(np.log(gamma), u, cdf) / cdf[-1])


def x_star(p: float) -> float:
    """Maximum of x^((p-1)/2) F(x): the x of the peak of gamma^(1-p) F(nu / (a_B gamma^2))."""
    res = minimize_scalar(lambda lx: -(0.5 * (p - 1.0) * lx + np.log(K.F(np.array([np.exp(lx)]))[0])),
                          bounds=(np.log(1e-3), np.log(30.0)), method="bounded", options={"xatol": 1e-8})
    return float(np.exp(res.x))


def peak_check(ens, c: np.ndarray, u: np.ndarray, nu: float, gamma_c: float | None = None) -> dict:
    """Grid peak of c_j against the peak of F(x) and of x^((p-1)/2) F(x) at the mean B_perp; with gamma_c,
    also whether the peak lies within 10% of the cut-off, where the slope estimate does not apply."""
    i = int(np.argmax(c))
    g_peak = float(np.exp(u[i]))
    a_b = K.a1 * PAPER.mean_bperp
    lg = np.log(g_peak) + np.array([-0.01, 0.01])
    dens = ens.density(np.exp(lg))
    p_loc = float(-np.diff(np.log(dens))[0] / np.diff(lg)[0]) if np.all(dens > 0) else float("nan")
    g029 = float(np.sqrt(nu * 1e9 / (X_PEAK_F * a_b)))
    out = {"gamma_peak": g_peak, "gamma_at_x0.29": g029, "ratio_to_x0.29": g_peak / g029, "p_local": p_loc}
    near_cut = gamma_c is not None and g_peak > 0.9 * gamma_c
    if gamma_c is not None:
        out["peak_within_10pct_of_gamma_c"] = near_cut
    if near_cut:  # the cut-off factor dominates the slope stencil: no power-law estimate of the peak
        out.update({"p_local": None, "x_star": None, "gamma_at_x_star": None, "ratio_to_x_star": None})
    elif np.isfinite(p_loc) and p_loc > 1.0:
        xs = x_star(p_loc)
        g_est = float(np.sqrt(nu * 1e9 / (xs * a_b)))
        out.update({"x_star": xs, "gamma_at_x_star": g_est, "ratio_to_x_star": g_peak / g_est})
    return out


def overlap(curves: dict, u: np.ndarray, gamma_c: float | None) -> dict:
    """Quantiles, cross fractions and overlap coefficients of one ensemble's contributions."""
    q = {nu: quantiles(c, u) for nu, c in curves.items()}
    g84_5, (g16_300, _, g84_300) = q[5][2], q[300]
    out = {"gamma_16_50_84": {f"{nu}GHz": v for nu, v in q.items()},
           "gamma_peak": {f"{nu}GHz": float(np.exp(u[np.argmax(c)])) for nu, c in curves.items()},
           "frac_above_gamma84_of_5GHz": {f"{nu}GHz": above(c, u, g84_5) for nu, c in curves.items()},
           "frac_from_central68_of_300GHz": {f"{nu}GHz": above(c, u, g16_300) - above(c, u, g84_300)
                                             for nu, c in curves.items()},
           "overlap_coefficient": {f"{a}-{b}GHz": trapz(np.minimum(curves[a], curves[b]), u)
                                   for a, b in ((5, 50), (5, 150), (5, 300), (50, 150), (50, 300), (150, 300),
                                                (100, 300), (40, 300))}}
    if gamma_c is not None:
        out["frac_within_of_gamma_c"] = {f"{d:g}": {f"{nu}GHz": above(c, u, (1.0 - d) * gamma_c)
                                                    for nu, c in curves.items()} for d in JP_SLIVERS}
    return out


def truth_check(checks: dict) -> dict:
    """Direct intensity at 1 and 300 GHz against the truth of the figure (same channel responses)."""
    z = np.load(TRUTH)
    nu = z["centres_dense"]
    out = {}
    for name, rec in checks.items():
        for ghz, k in ((1, 0), (300, -1)):
            if not np.isclose(nu[k], ghz * 1e9, rtol=1e-12):
                raise SystemExit(f"dense channel {k} is not at {ghz} GHz")
            out[f"{name}_{ghz}GHz_rel_diff"] = rec[f"{ghz}GHz"]["I_direct"] / float(z[f"truth_{name}"][k]) - 1.0
    return out


def load(path: Path = CURVES) -> dict:
    """Curves written by main(): {'ln_gamma', 'gamma', (name, nu_ghz): c}; stops if the file is missing."""
    if not path.exists():
        raise SystemExit(f"{relative(path)} is missing: run python contributions.py first")
    z = np.load(path)
    out = {"ln_gamma": z["ln_gamma"], "gamma": z["gamma"]}
    for name in ROWS:
        for nu in DRAWN_GHZ + EXTRA_GHZ:
            out[(name, nu)] = z[f"c_{name}_{nu}GHz"]
    return out


def main() -> None:
    ens = reference_ensembles(PAPER)
    gamma_c = float(ens["E4-JP"].gamma_c)
    u = ln_gamma_grid(gamma_c)
    freqs = tuple(sorted(DRAWN_GHZ + EXTRA_GHZ))
    kbar = kernels_on_grid(u, freqs)
    npz = {"ln_gamma": u, "gamma": np.exp(u), "cell_edges": PAPER.edges, "gamma_c_E4-JP": gamma_c}
    norm, peaks, over = {}, {}, {}
    for name in ROWS:
        curves, norm[name] = contributions(ens[name], u, kbar)
        cut = gamma_c if name == "E4-JP" else None
        peaks[name] = {f"{nu}GHz": peak_check(ens[name], curves[nu], u, nu, cut) for nu in freqs}
        over[name] = overlap(curves, u, cut)
        npz.update({f"c_{name}_{nu}GHz": c for nu, c in curves.items()})
    worst = max(abs(r["integral_minus_1"]) for rec in norm.values() for r in rec.values())
    if worst > NORM_TOL:
        raise SystemExit(f"normalisation off by {worst:.3g} > {NORM_TOL:g}")
    np.savez(CURVES, **npz)
    write_json(RESULTS, {
        "description": __doc__, "drawn_GHz": DRAWN_GHZ, "extra_GHz": EXTRA_GHZ,
        "grid": {"n_points": int(u.size), "uniform_points": N_UNIFORM, "cut_points": N_CUT,
                 "cut_t_range": CUT_T, "gamma_range": [float(np.exp(u[0])), float(np.exp(u[-1]))]},
        "a_B_Hz_at_mean_Bperp": K.a1 * PAPER.mean_bperp, "mean_Bperp_muG": PAPER.mean_bperp,
        "gamma_c_E4-JP": gamma_c, "cell_edges": PAPER.edges,
        "checks": {"normalisation_tol": NORM_TOL, "max_abs_integral_minus_1": worst, "normalisation": norm,
                   "direct_vs_figure_truth": truth_check(norm), "peak": peaks},
        "overlap": over,
        "outputs": {relative(CURVES): sha256(CURVES)},
        "provenance": provenance(__file__, T0, inputs=(TRUTH,)),
    })
    print(f"max |int c - 1| = {worst:.2e}; wrote {relative(CURVES)}, {relative(RESULTS)}")


if __name__ == "__main__":
    main()
