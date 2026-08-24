"""Tests for espectrolab.viz — figures build and are reproducible.

These tests require Plotly. They are skipped automatically when plotly is
not installed (e.g. a core-only CI environment), keeping the viz layer
optional per pyproject extras.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

plotly_available = importlib.util.find_spec("plotly") is not None
pytestmark = pytest.mark.skipif(not plotly_available, reason="plotly not installed")

from espectrolab import analysis, viz  # noqa: E402
from espectrolab.io import Spectrum  # noqa: E402


def _spec_with_peak():
    wn = np.linspace(4000, 500, 400)
    a = 0.5 * np.exp(-((wn - 1725) ** 2) / (2 * 8 ** 2))
    return Spectrum(wn, a, scale="absorbance")


def test_spectrum_figure_builds():
    spec = _spec_with_peak()
    peaks = analysis.detect_peaks(spec)
    fig = viz.spectrum_figure(spec, peaks=peaks, title="Teste")
    assert fig is not None
    # line trace + peaks markers + top-N text labels
    assert len(fig.data) == 3
    assert fig.layout.xaxis.range == (4000, 500)


def test_comparison_figure_builds():
    specs = {"A": _spec_with_peak(),
             "B": _spec_with_peak()}
    fig = viz.comparison_figure(specs, show_absorbance=True)
    assert fig is not None
    assert len(fig.data) == 2


def test_figure_reproducible_from_same_inputs():
    spec = _spec_with_peak()
    f1 = viz.spectrum_figure(spec)
    f2 = viz.spectrum_figure(spec)
    # identical trace data given identical input
    np.testing.assert_array_equal(f1.data[0].x, f2.data[0].x)
    np.testing.assert_array_equal(f1.data[0].y, f2.data[0].y)
