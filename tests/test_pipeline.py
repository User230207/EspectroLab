"""End-to-end pipeline test: a synthetic FTIR spectrum is taken from raw
text through normalization, preprocessing, analysis, and metadata
recording — verifying the full raw -> processed -> analysis flow and that
processing parameters are preserved for reproducibility.
"""

from __future__ import annotations

import numpy as np

from espectrolab import analysis, preprocessing
from espectrolab.io import parse_text

RAW = """# synthetic percent-transmittance spectrum, PU-like
4000 92
3500 90
3300 70
3000 55
2920 48
2850 52
1725 20
1530 65
1220 58
1080 60
500 88
"""


def test_full_pipeline_records_parameters():
    spec = parse_text(RAW, scale="percent")
    assert spec.scale == "percent"

    # Preprocess explicitly, recording each step in metadata.
    spec = preprocessing.correct_baseline(spec, lam=1e5, p=0.01)
    spec = preprocessing.atr_correct(spec, angle_deg=45, n_sample=1.5)
    spec = preprocessing.smooth_spectrum(spec, window=11, polyorder=3)

    # Analysis
    peaks = analysis.detect_peaks(spec, prominence_min=0.02)
    assert not peaks.empty
    # a real peak must be detected in the mid-IR fingerprint/functional region
    assert peaks["Wavenumber"].min() < 3600
    # and an integral over a populated band window must be finite
    area = analysis.band_integral(spec, 2800, 3000)
    assert np.isfinite(area)

    # Reproducibility: every transformation parameter is in metadata.
    meta = spec.metadata
    assert "baseline" in meta and "atr" in meta and "smooth" in meta
    assert meta["atr"]["angle_deg"] == 45


def test_pipeline_is_deterministic():
    s1 = preprocessing.correct_baseline(parse_text(RAW, scale="percent"))
    s2 = preprocessing.correct_baseline(parse_text(RAW, scale="percent"))
    np.testing.assert_array_equal(s1.absorbance, s2.absorbance)
