"""Signal preprocessing for FTIR spectra.

Every transform is explicit, parametrized, documented, and (where
possible) tested against synthetic data. Transforms operate on the
internal :class:`~espectrolab.io.Spectrum` representation: baseline
correction and smoothing are applied to *absorbance*, while ATR
correction is a physical transform applied to *transmittance*.

Pipeline position (per project design):

    raw -> io (normalized) -> preprocessing -> processed -> analysis
"""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve

from .io import Spectrum


def _record_step(spec: Spectrum, step: str) -> Spectrum:
    """Append a processing step to a Spectrum's provenance (immutable raw).

    Returns ``spec`` unchanged except for ``metadata['processing_history']``.
    The raw signal is never modified in place.
    """
    hist = list(spec.metadata.get("processing_history", []))
    hist.append(step)
    spec.metadata["processing_history"] = hist
    return spec

# ── Baseline correction (Asymmetric Least Squares) ───────────────────────
# Eilers & Boelens, "Baseline Correction with Asymmetric Least Squares
# Smoothing" (2003). Fits a smooth, non-negative baseline under the
# spectrum by penalizing the second derivative; ``p`` weights points
# above/below the baseline asymmetrically so absorbance peaks are not
# pulled down.


def baseline_als(y: np.ndarray, lam: float = 1e5, p: float = 0.01,
                 niter: int = 10) -> np.ndarray:
    """Estimate the baseline of absorbance ``y`` via asymmetric LS.

    Parameters
    ----------
    lam : float
        Smoothness penalty (larger = smoother baseline). Typical 1e2..1e7.
    p : float
        Asymmetry (0<p<1). Smaller ``p`` fits the baseline beneath peaks.
    niter : int
        Number of iterative re-weighting steps.

    Returns
    -------
    np.ndarray
        Estimated baseline, same shape as ``y``.
    """
    y = np.asarray(y, dtype=float)
    L = len(y)
    if L < 3:
        return np.zeros_like(y)
    # Second-difference matrix D of shape (L-2, L); D.T @ D is (L, L).
    # Forward difference: row i has weights [+1, -2, +1] at columns i, i+1, i+2.
    D = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(L - 2, L))
    D_sp = csc_matrix(lam * (D.T @ D))
    w = np.ones(L)
    z = y.copy()
    for _ in range(niter):
        W = diags(w, 0)
        Z = W + D_sp
        z = spsolve(Z.tocsc(), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def correct_baseline(spec: Spectrum, lam: float = 1e5, p: float = 0.01,
                     niter: int = 10) -> Spectrum:
    """Return a baseline-corrected copy.

    Smoothing/baseline operate on the technique-agnostic ``spec.signal``
    (absorbance for FTIR, raw intensity for other techniques), so the
    transforms are correct for every backend, not only FTIR.
    """
    y = spec.signal
    out = np.full_like(y, np.nan)
    valid = ~np.isnan(y)
    if valid.sum() >= 3:
        bl = baseline_als(y[valid], lam=lam, p=p, niter=niter)
        out[valid] = y[valid] - bl
    return _record_step(
        Spectrum(
            wavenumber=spec.wavenumber,
            intensity=out,
            scale="absorbance",
            technique=spec.technique,
            axis=spec.axis,
            signal_meta=spec.signal_meta,
            metadata={**spec.metadata, "baseline": {"lam": lam, "p": p, "niter": niter}},
        ),
        f"baseline_als(lam={lam},p={p},niter={niter})",
    )


# ── Smoothing (Savitzky-Golay) ──────────────────────────────────────────


def smooth(y: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing of ``y``.

    The window is forced odd and at least ``polyorder + 2``; short arrays
    are returned unchanged.
    """
    y = np.asarray(y, dtype=float)
    window = window if window % 2 == 1 else window + 1
    window = max(window, polyorder + 2)
    if len(y) < window:
        return y
    return savgol_filter(y, window_length=window, polyorder=polyorder)


def smooth_spectrum(spec: Spectrum, window: int = 11,
                   polyorder: int = 3) -> Spectrum:
    """Return a smoothed copy.

    Smoothing operates on the technique-agnostic ``spec.signal`` (absorbance
    for FTIR, raw intensity for other techniques), so it is correct for
    every backend. Invalid points (NaN) are left untouched so they are not
    smeared into neighboring valid data.
    """
    y = spec.signal
    out = y.copy()
    valid = ~np.isnan(y)
    if valid.sum() >= max(window, polyorder + 2):
        out[valid] = smooth(y[valid], window=window, polyorder=polyorder)
    return _record_step(
        Spectrum(
            wavenumber=spec.wavenumber,
            intensity=out,
            scale="absorbance",
            technique=spec.technique,
            axis=spec.axis,
            signal_meta=spec.signal_meta,
            metadata={**spec.metadata, "smooth": {"window": window, "polyorder": polyorder}},
        ),
        f"smooth_sg(window={window},polyorder={polyorder})",
    )


# ── ATR correction ───────────────────────────────────────────────────────
# In ATR, the measured "absorbance" depends on penetration depth d_p, which
# is frequency-dependent: d_p ∝ λ / (2 n2 sqrt(sin²θ - (n1/n2)²)).
# A common compensation (Fahrenfort / Harrick) scales the raw ATR signal by
# n² d_p to approximate the transmission absorbance:
#
#     A_tr(w) ∝ A_ATR(w) · n(w)² · d_p(w)
#
# Because d_p is proportional to λ = 1/ν, the raw factor carries a 1/ν
# dependence with large (unit-dependent) magnitude. For *comparability*
# across samples we normalize by the same factor evaluated at a reference
# wavenumber (wn_ref), so the correction adjusts the spectral SHAPE while
# keeping the magnitude near the original ATR absorbance:
#
#     A_cor(w) = A_ATR(w) · [n² · d_p(w)] / [n² · d_p(wn_ref)]
#              = A_ATR(w) · d_p(w) / d_p(wn_ref)
#
# Limitations (document these in any report):
#   * Requires the sample refractive index n; here a scalar n (no n(ν)).
#   * Assumes single, weak reflection on a flat sample.
#   * First-order: makes spectra across samples comparable, not absolute.
#   * Not a substitute for instrument-validated ATR.


def penetration_depth(wavenumber: np.ndarray, angle_deg: float = 45.0,
                      n_sample: float = 1.5, n_crystal: float = 2.4) -> np.ndarray:
    """ATR penetration depth d_p(w) in arbitrary units.

    d_p(ν) = λ / (2 π n2 sqrt(sin²θ - (n1/n2)²)),  λ = 1/ν (ν in cm⁻¹).
    Larger at longer wavelength (lower wavenumber).
    """
    wn = np.asarray(wavenumber, dtype=float)
    theta = np.deg2rad(angle_deg)
    sin_term = np.sin(theta) ** 2 - (n_sample / n_crystal) ** 2
    sin_term = np.clip(sin_term, 1e-6, None)
    wavelength = 1.0 / wn  # cm
    return wavelength / (2 * np.pi * n_sample * np.sqrt(sin_term))


def atr_correct(spec: Spectrum, angle_deg: float = 45.0,
                n_sample: float = 1.5, n_crystal: float = 2.4,
                n_reflections: int = 1, wn_ref: float = 1000.0) -> Spectrum:
    """Return an ATR-corrected copy (first-order Harrick compensation).

    The raw ATR absorbance is scaled by ``d_p(w) / d_p(wn_ref)`` (the
    reference-normalized penetration depth), correcting the frequency
    dependence of the ATR measurement while keeping the magnitude near the
    original signal. See the module docstring for the method and
    limitations.

    Parameters
    ----------
    angle_deg, n_sample, n_crystal : see :func:`penetration_depth`.
    n_reflections : int
        Number of internal reflections (kept for parameter provenance; it
        cancels in the normalized ratio and is recorded for auditing).
    wn_ref : float
        Reference wavenumber (cm⁻¹) at which the correction factor is 1.
    """
    wn = spec.wavenumber
    dp = penetration_depth(wn, angle_deg=angle_deg,
                           n_sample=n_sample, n_crystal=n_crystal)
    dp_ref = penetration_depth(np.array([wn_ref]), angle_deg=angle_deg,
                               n_sample=n_sample, n_crystal=n_crystal)[0]
    factor = dp / dp_ref  # ~1 at wn_ref, >1 at lower wn
    a_atr = spec.absorbance
    a_corrected = a_atr * factor
    return _record_step(
        Spectrum(
            wavenumber=wn,
            intensity=a_corrected,
            scale="absorbance",
            metadata={
                **spec.metadata,
                "atr": {
                    "angle_deg": angle_deg,
                    "n_sample": n_sample,
                    "n_crystal": n_crystal,
                    "n_reflections": int(n_reflections),
                    "wn_ref": wn_ref,
                },
            },
        ),
        f"atr_correct(angle={angle_deg},n_sample={n_sample},wn_ref={wn_ref})",
    )
