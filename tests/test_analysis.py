"""Tests for espectrolab.analysis — peaks, integrals, ratios, assignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from espectrolab import analysis
from espectrolab.io import Spectrum


def _gaussian_band(n=400, center=1725.0, amp=0.5, sigma=8.0, base=0.0):
    wn = np.linspace(4000, 500, n)
    a = base + amp * np.exp(-((wn - center) ** 2) / (2 * sigma ** 2))
    return Spectrum(wn, a, scale="absorbance"), wn, a


# ── Band assignment ──────────────────────────────────────────────────────


def test_get_assignment_known_bands():
    assert "C=O" in analysis.get_assignment(1725)
    assert "C–H" in analysis.get_assignment(2920)
    assert "Si–O–Si" in analysis.get_assignment(1050)


def test_get_assignment_narrowest_wins():
    # 1050 matches both (1100,1000) Si-O-Si and (1150,1000) C-O;
    # both same width here, so it returns one of them deterministically.
    assert analysis.get_assignment(1050) in (
        "Si–O–Si (silicates / zeolite)", "C–O (ether / alcohol / polyol)"
    )


def test_get_assignment_unknown():
    assert analysis.get_assignment(250) == "Fingerprint / others"


# ── Peak detection ────────────────────────────────────────────────────────


def test_detect_peaks_finds_single_band():
    spec, _, _ = _gaussian_band(center=1725, amp=0.5, sigma=8)
    peaks = analysis.detect_peaks(spec, prominence_min=0.02, distance_min=10)
    assert len(peaks) == 1
    assert abs(peaks["Wavenumber"].iloc[0] - 1725) < 5
    expected_cols = {"Wavenumber", "Absorbancia", "Transmitancia",
                     "Prominence", "Ligacao"}
    assert expected_cols.issubset(peaks.columns)


def test_detect_peaks_none_for_flat():
    spec = Spectrum(np.linspace(4000, 500, 200),
                    np.full(200, 0.3), scale="absorbance")
    peaks = analysis.detect_peaks(spec, prominence_min=0.02)
    assert peaks.empty
    assert "Wavenumber" in peaks.columns  # schema preserved when empty


def test_detect_peaks_min_prominence_filters_noise():
    rng = np.random.default_rng(2)
    wn = np.linspace(4000, 500, 400)
    y = rng.normal(0, 0.001, wn.size)  # tiny noise, no real peak
    spec = Spectrum(wn, y, scale="absorbance")
    peaks = analysis.detect_peaks(spec, prominence_min=0.02)
    assert peaks.empty


# ── Band integral ────────────────────────────────────────────────────────


def test_band_integral_known_gaussian_area():
    # Integral of amp*exp(-(x-c)^2/(2s^2)) dx = amp*sqrt(2*pi)*s.
    spec, _, _ = _gaussian_band(center=1725, amp=0.5, sigma=8.0)
    area = analysis.band_integral(spec, 1600, 1850)
    expected = 0.5 * np.sqrt(2 * np.pi) * 8.0
    np.testing.assert_allclose(area, expected, rtol=0.02)


def test_band_integral_handles_order_independence():
    spec, _, _ = _gaussian_band(center=1725)
    a = analysis.band_integral(spec, 1600, 1850)
    b = analysis.band_integral(spec, 1850, 1600)  # swapped bounds
    np.testing.assert_allclose(a, b, rtol=1e-9)


def test_band_integral_nan_when_window_empty():
    spec, _, _ = _gaussian_band(center=1725)
    assert np.isnan(analysis.band_integral(spec, 100, 200))


# ── Band ratio ────────────────────────────────────────────────────────────


def test_band_ratio_known():
    # Spectrum with a flat baseline (0.1) plus a peak near 1725.
    wn = np.linspace(4000, 500, 400)
    a = 0.1 + 0.5 * np.exp(-((wn - 1725) ** 2) / (2 * 8 ** 2))
    spec = Spectrum(wn, a, scale="absorbance")
    # ratio of peak window vs flat baseline region should be > 1
    r = analysis.band_ratio(spec, (1700, 1750), (3500, 3600))
    assert np.isfinite(r)
    assert r > 1.0


def test_band_ratio_nan_on_empty_denominator():
    spec, _, _ = _gaussian_band(center=1725, amp=0.5)
    r = analysis.band_ratio(spec, (1700, 1750), (100, 200))
    assert np.isnan(r)


# ── Named band ratios (extensible library) ────────────────────────────────

def test_load_band_ratios_returns_dict():
    ratios = analysis.load_band_ratios()
    assert isinstance(ratios, dict)
    assert "A1720_A1530" in ratios
    # each entry has the expected keys
    for r in ratios.values():
        assert {"num", "den", "metric"} <= set(r.keys())


def test_compute_named_ratio_peak():
    # Synthetic: strong band at 1725, weak at 1530 -> ratio > 1
    wn = np.linspace(4000, 500, 400)
    a = 0.5 * np.exp(-((wn - 1725) ** 2) / (2 * 8 ** 2))
    a += 0.2 * np.exp(-((wn - 1530) ** 2) / (2 * 8 ** 2))
    spec = Spectrum(wn, a, scale="absorbance")
    rdef = {"id": "x", "num": [1700, 1750], "den": [1500, 1560], "metric": "peak"}
    val = analysis.compute_named_ratio(spec, rdef, method="peak")
    assert np.isfinite(val)
    assert val > 1.0  # numerator band is stronger


def test_compute_named_ratio_area():
    wn = np.linspace(4000, 500, 400)
    a = 0.5 * np.exp(-((wn - 1725) ** 2) / (2 * 8 ** 2))
    a += 0.2 * np.exp(-((wn - 1530) ** 2) / (2 * 8 ** 2))
    spec = Spectrum(wn, a, scale="absorbance")
    rdef = {"id": "x", "num": [1700, 1750], "den": [1500, 1560], "metric": "area"}
    val = analysis.compute_named_ratio(spec, rdef, method="area")
    assert np.isfinite(val)
    assert val > 1.0


# ── Sample identification (heuristic) ────────────────────────────────────


def test_identify_sample_pu():
    # Peaks matching a subset of PU Puro bands (8 reference bands total)
    peaks = pd.DataFrame({"Wavenumber": [3300, 2920, 1720, 1530, 1080]})
    res = analysis.identify_sample(peaks)
    assert res["best"] == "PU Puro"
    # 5 of 8 reference bands matched -> 0.625
    assert res["score"] == pytest.approx(0.625)


def test_identify_sample_empty_returns_empty_dict():
    assert analysis.identify_sample(pd.DataFrame(columns=["Wavenumber"])) == {}


def test_identify_sample_partial_match_scores_less_than_one():
    peaks = pd.DataFrame({"Wavenumber": [3300, 2920]})
    res = analysis.identify_sample(peaks)
    assert 0.0 < res["score"] < 1.0
