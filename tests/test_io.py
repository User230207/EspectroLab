"""Tests for espectrolab.io — parsing, normalization, and the Spectrum model."""

from __future__ import annotations

import numpy as np
import pytest

from espectrolab.io import Spectrum, parse_csv_xlsx, parse_text, read_spectrum

# ── Synthetic builders ───────────────────────────────────────────────────


def _synth_csv(n: int = 200) -> str:
    rng = np.random.default_rng(0)
    wn = np.linspace(4000, 500, n)
    # percent transmittance 0..100 with a dip
    t = 90.0 - 40.0 * np.exp(-((wn - 1725) ** 2) / (2 * 25 ** 2))
    t += rng.normal(0, 0.3, n)
    lines = [f"{w:.2f},{v:.3f}" for w, v in zip(wn, t, strict=True)]
    return "\n".join(lines)


def _synth_abs(n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    wn = np.linspace(4000, 500, n)
    a = 0.5 * np.exp(-((wn - 1725) ** 2) / (2 * 8 ** 2))
    return wn, a


# ── Spectrum model ───────────────────────────────────────────────────────


def test_spectrum_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        Spectrum(np.array([1.0, 2.0]), np.array([1.0]))


def test_spectrum_rejects_empty():
    with pytest.raises(ValueError):
        Spectrum(np.array([]), np.array([]))


def test_spectrum_rejects_bad_scale():
    with pytest.raises(ValueError):
        Spectrum(np.array([1.0]), np.array([1.0]), scale="nonsense")


def test_transmittance_absorbance_roundtrip():
    wn, a = _synth_abs()
    spec = Spectrum(wn, a, scale="absorbance")
    # absorbance -> transmittance -> absorbance should recover A
    t = spec.transmittance
    rec = -np.log10(t.clip(min=1e-6))
    np.testing.assert_allclose(rec, a, atol=1e-9)
    np.testing.assert_allclose(spec.absorbance, a, atol=1e-12)


def test_percent_scale_conversion():
    wn = np.array([1000.0, 2000.0])
    # 100%T -> A=0 ; 10%T -> A=1
    spec = Spectrum(wn, np.array([100.0, 10.0]), scale="percent")
    np.testing.assert_allclose(spec.transmittance, [1.0, 0.1], atol=1e-9)
    np.testing.assert_allclose(spec.absorbance, [0.0, 1.0], atol=1e-9)


def test_zero_transmittance_becomes_nan():
    # T=0 is invalid (detector overflow / no signal), not a real band.
    wn = np.array([500.0, 1000.0, 2000.0])
    # 0%, 50%, 100% transmittance
    spec = Spectrum(wn, np.array([0.0, 50.0, 100.0]), scale="percent")
    assert np.isnan(spec.transmittance[0])
    assert np.isnan(spec.absorbance[0])
    # valid points still convert correctly
    np.testing.assert_allclose(spec.transmittance[1:], [0.5, 1.0], atol=1e-9)


def test_trim_restricts_range():
    wn = np.array([4000.0, 2000.0, 300.0])
    spec = Spectrum(wn, np.array([1.0, 2.0, 3.0]))
    trimmed = spec.trim(wn_min=500, wn_max=4000)
    assert set(trimmed.wavenumber) == {4000.0, 2000.0}


# ── Parsing ──────────────────────────────────────────────────────────────


def test_parse_text_percent():
    text = "4000 100\n3000 80\n2000 50\n500 90"
    spec = parse_text(text, scale="percent")
    assert spec.scale == "percent"
    assert len(spec.wavenumber) == 4
    np.testing.assert_allclose(spec.transmittance, [1.0, 0.8, 0.5, 0.9])


def test_parse_text_skips_comments_and_blanks():
    text = "# header\n\n4000 100\n3000 80"
    spec = parse_text(text, scale="percent")
    assert len(spec.wavenumber) == 2


def test_parse_text_raises_on_no_data():
    with pytest.raises(ValueError):
        parse_text("just text no numbers", scale="absorbance")


def test_parse_csv_xlsx_whitespace_and_comma():
    csv = _synth_csv()
    spec = parse_csv_xlsx(csv.encode("utf-8"), "csv", scale="percent")
    assert spec.scale == "percent"
    assert len(spec.wavenumber) == 200
    # sorted descending by wavenumber
    w = spec.wavenumber
    assert np.all(np.diff(w) <= 0)


def test_parse_csv_xlsx_semicolon_decimal():
    # comma as decimal separator, semicolon as field separator
    lines = [
        "4000,0;100,0", "3500,0;90,0", "3000,0;80,0",
        "2500,0;70,0", "2000,0;50,0",
    ]
    spec = parse_csv_xlsx(("\n".join(lines)).encode("utf-8"), "csv",
                          scale="percent")
    np.testing.assert_allclose(spec.transmittance, [1.0, 0.9, 0.8, 0.7, 0.5])


def test_parse_csv_xlsx_records_scale_in_metadata():
    csv = _synth_csv()
    spec = parse_csv_xlsx(csv.encode("utf-8"), "csv", scale="percent")
    assert spec.metadata["scale"] == "percent"


def test_read_spectrum_from_file(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text(_synth_csv())
    spec = read_spectrum(p, scale="percent")
    assert len(spec.wavenumber) == 200
    # raw file untouched (not overwritten) — trivially true since we only read
    assert p.read_text() == _synth_csv()


def test_scale_inference_percent_vs_abs():
    # values > 2 -> percent
    spec_p = parse_text("1000 95\n2000 50", scale=None)
    assert spec_p.scale == "percent"
    # values in 0..1 -> fraction
    spec_f = parse_text("1000 0.95\n2000 0.50", scale=None)
    assert spec_f.scale == "fraction"
