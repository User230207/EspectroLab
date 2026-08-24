"""DRX technique: parsing, peak detection, and phase matching."""

from __future__ import annotations

from pathlib import Path

import espectrolab as el
from espectrolab import analysis as an
from espectrolab.io import parse_xy
from espectrolab.techniques import get_backend

DATA = Path(__file__).parent / "data" / "drx" / "quartz_synthetic.xy"


def test_parse_xy_reads_drx_with_correct_axes():
    content = DATA.read_bytes()
    spec = parse_xy(content, source="test", technique="drx")
    assert spec.metadata["n_points"] == 1400
    assert spec.technique == "drx"
    assert spec.axis.quantity == "2θ"
    assert spec.axis.unit == "°"
    assert spec.signal_meta.quantity == "contagem"
    assert spec.signal_meta.unit == "cps"


def test_drx_detect_peaks_finds_quartz_peaks():
    spec = parse_xy(DATA.read_bytes(), source="test", technique="drx")
    peaks = el.detect_peaks(spec, prominence_min=30.0, distance_min=5)
    # The 12 known quartz reflections should be recovered.
    assert len(peaks) == 12
    obs = [round(float(v), 1) for v in peaks["Wavenumber"].values]
    assert 26.6 in obs and 20.9 in obs and 68.1 in obs


def test_drx_phase_matching_identifies_quartz():
    spec = parse_xy(DATA.read_bytes(), source="test", technique="drx")
    peaks = el.detect_peaks(spec, prominence_min=30.0, distance_min=5)
    res = an.match_phases(peaks)
    assert res["matches"][0]["key"] == "quartz"
    assert res["matches"][0]["score"] == 1.0
    assert res["warning"]  # inference warning must always be present


def test_drx_backend_has_phase_matching_capability():
    be = get_backend("drx")
    assert "phase_matching" in be.analysis
    # DRX peaks are narrow/high-resolution: defaults must NOT smooth (it
    # would erase real peaks) and must use a high prominence to reject noise.
    assert be.default_smooth is False
    assert be.default_prominence == 100.0
