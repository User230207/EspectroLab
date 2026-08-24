"""Tests for the multi-technique dispatch (techniques + Spectrum.technique)."""

from __future__ import annotations

import numpy as np

from espectrolab import techniques
from espectrolab.io import Spectrum, parse_text
from espectrolab.viz import signal_figure, signal_figure_mpl


def _raman_quartz():
    # Synthetic quartz Raman: peaks near 128, 207, 464 cm-1 (intensity, cps)
    wn = np.linspace(50, 1200, 600)
    y = 50.0 + 30 * np.exp(-((wn - 128) ** 2) / (2 * 6 ** 2))
    y += 20 * np.exp(-((wn - 207) ** 2) / (2 * 5 ** 2))
    y += 80 * np.exp(-((wn - 464) ** 2) / (2 * 8 ** 2))
    return Spectrum(wn, y, scale="absorbance", technique="raman")


def test_backends_registry():
    techs = techniques.available_techniques()
    keys = {t.key for t in techs}
    assert {"ftir", "raman", "drx", "tga"} <= keys


def test_get_backend_defaults_to_ftir():
    assert techniques.get_backend("unknown").key == "ftir"
    assert techniques.get_backend("raman").ftir_like is False


def test_spectrum_signal_ftir_vs_raman():
    # FTIR signal = absorbance; Raman signal = raw intensity
    ftir = Spectrum(
        np.array([1000.0, 2000.0]),
        np.array([100.0, 10.0]), scale="percent", technique="ftir",
    )
    assert np.allclose(ftir.signal, ftir.absorbance, equal_nan=True)
    raman = Spectrum(
        np.array([100.0, 200.0]), np.array([500.0, 10.0]),
        scale="absorbance", technique="raman",
    )
    assert np.allclose(raman.signal, raman.intensity)


def test_raman_parses_with_technique():
    text = "100 500\n128 800\n207 300\n464 900\n1200 50"
    spec = parse_text(text, technique="raman")
    assert spec.technique == "raman"
    # peaks detected in the synthetic signal
    from espectrolab.analysis import detect_peaks
    pk = detect_peaks(spec, prominence_min=1.0, distance_min=1)
    assert not pk.empty


def test_signal_figure_raman_labels():
    raman = _raman_quartz()
    fig = signal_figure(raman, dark=False)
    # x-axis label should come from the Raman backend (Raman shift)
    xaxis = fig.layout.xaxis
    assert "Raman shift" in xaxis.title.text
    yaxis = fig.layout.yaxis
    assert "Intensidade" in yaxis.title.text


def test_signal_figure_mpl_raman():
    raman = _raman_quartz()
    fig = signal_figure_mpl(raman, dark=False)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)
