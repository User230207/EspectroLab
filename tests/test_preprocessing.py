"""Tests for espectrolab.preprocessing — baseline, smoothing, ATR."""

from __future__ import annotations

import numpy as np

from espectrolab import preprocessing
from espectrolab.io import Spectrum


def _flat(n=300):
    wn = np.linspace(4000, 500, n)
    return Spectrum(wn, np.full(n, 0.3), scale="absorbance")


def _with_drift(n=300):
    wn = np.linspace(4000, 500, n)
    return Spectrum(wn, 0.02 * np.linspace(0, 1, n), scale="absorbance")


def _with_peak(n=300):
    wn = np.linspace(4000, 500, n)
    y = 0.5 * np.exp(-((wn - 1725) ** 2) / (2 * 8 ** 2))
    y += 0.02 * np.linspace(0, 1, n)
    return Spectrum(wn, y, scale="absorbance")


# ── Baseline ALS ─────────────────────────────────────────────────────────


def test_baseline_flat_is_constant():
    spec = _flat()
    bl = preprocessing.baseline_als(spec.absorbance)
    np.testing.assert_allclose(bl, 0.3, atol=1e-6)


def test_baseline_tracks_linear_drift():
    spec = _with_drift()
    bl = preprocessing.baseline_als(spec.absorbance, lam=1e5, p=0.01)
    np.testing.assert_allclose(bl, spec.absorbance, atol=1e-4)


def test_correct_baseline_leaves_peak_shape():
    spec = _with_peak()
    corrected = preprocessing.correct_baseline(spec)
    # after baseline correction, the baseline region (~ far from peak) ~ 0
    far = (spec.wavenumber > 3000) | (spec.wavenumber < 800)
    assert np.abs(corrected.absorbance[far]).max() < 0.05


def test_correct_baseline_records_params():
    spec = _with_peak()
    corrected = preprocessing.correct_baseline(spec, lam=1e4, p=0.02, niter=8)
    assert corrected.metadata["baseline"] == {"lam": 1e4, "p": 0.02, "niter": 8}


def test_baseline_short_array_safe():
    spec = Spectrum(np.array([1.0, 2.0]), np.array([0.1, 0.2]))
    bl = preprocessing.baseline_als(spec.absorbance)
    assert bl.shape == (2,)


# ── Smoothing (Savitzky-Golay) ───────────────────────────────────────────


def test_smooth_preserves_peak_position():
    # Wide band (sigma=40 cm⁻¹) on a ~9 cm⁻¹ grid is well resolved; SG
    # smoothing should preserve the peak amplitude.
    wn = np.linspace(4000, 500, 400)
    y = 0.5 * np.exp(-((wn - 1725) ** 2) / (2 * 40 ** 2)) + 0.02 * np.linspace(0, 1, 400)
    spec = Spectrum(wn, y, scale="absorbance")
    sm = preprocessing.smooth_spectrum(spec, window=11, polyorder=3)
    assert sm.absorbance.max() > 0.4


def test_smooth_short_array_unchanged():
    y = np.array([1.0, 2.0, 3.0])
    out = preprocessing.smooth(y, window=51)
    np.testing.assert_array_equal(out, y)


def test_smooth_reduces_noise():
    rng = np.random.default_rng(1)
    wn = np.linspace(4000, 500, 400)
    base = 0.3 * np.exp(-((wn - 1700) ** 2) / (2 * 40 ** 2))
    noisy = base + rng.normal(0, 0.05, wn.size)
    spec = Spectrum(wn, noisy, scale="absorbance")
    sm = preprocessing.smooth_spectrum(spec, window=21, polyorder=3)
    # RMS of smoothed should be closer to noise-free base than raw noisy
    raw_rms = np.sqrt(np.mean((noisy - base) ** 2))
    sm_rms = np.sqrt(np.mean((sm.absorbance - base) ** 2))
    assert sm_rms < raw_rms


# ── ATR correction ───────────────────────────────────────────────────────


def test_penetration_depth_decreases_with_wavenumber():
    wn = np.array([600.0, 2000.0, 3500.0])
    dp = preprocessing.penetration_depth(wn, angle_deg=45, n_sample=1.5)
    assert np.all(np.diff(dp) < 0)  # longer wavelength -> larger dp


def test_atr_records_params():
    spec = _with_peak()
    atr = preprocessing.atr_correct(spec, angle_deg=45, n_sample=1.5,
                                    n_crystal=2.4, n_reflections=2)
    assert atr.metadata["atr"]["angle_deg"] == 45
    assert atr.metadata["atr"]["n_reflections"] == 2
    assert "wn_ref" in atr.metadata["atr"]


def test_atr_correction_shape_lowers_high_frequency_weight():
    # ATR over-weights low wavenumber (high dp); the correction divides by
    # the normalized dp, so the corrected absorbance is LARGER at low wn
    # than at high wn for a flat ATR input.
    wn = np.linspace(4000, 500, 300)
    a = np.full_like(wn, 0.5)  # flat ATR absorbance
    spec = Spectrum(wn, a, scale="absorbance")
    atr = preprocessing.atr_correct(spec, angle_deg=45, n_sample=1.5)
    lo = atr.absorbance[np.argmin(np.abs(wn - 600))]
    hi = atr.absorbance[np.argmin(np.abs(wn - 3500))]
    assert lo > hi  # corrected: low wn emphasized relative to high wn


def test_atr_preserves_magnitude_around_reference():
    # At wn_ref (on the grid) the factor is exactly 1, so corrected
    # absorbance equals the original there.
    wn = np.linspace(4000, 500, 3501)  # step 1 cm⁻¹ -> 1000 is a grid point
    a = 0.5 + 0.3 * np.exp(-((wn - 1000) ** 2) / (2 * 30 ** 2))
    spec = Spectrum(wn, a, scale="absorbance")
    atr = preprocessing.atr_correct(spec, wn_ref=1000.0)
    at_1000 = atr.absorbance[np.argmin(np.abs(wn - 1000))]
    assert abs(at_1000 - 0.8) < 1e-9
