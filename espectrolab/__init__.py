"""EspectroLab: a reproducible FTIR spectroscopy toolkit."""

from __future__ import annotations

from . import analysis, constants, data_model, io, parsers, preprocessing, report, viz
from .analysis import (
    band_integral,
    band_ratio,
    compute_named_ratio,
    detect_onsets,
    detect_peaks,
    get_assignment,
    identify_sample,
    load_band_ratios,
    load_drx_phases,
    match_phases,
)
from .io import Spectrum, parse_csv_xlsx, parse_text, read_spectrum
from .preprocessing import (
    atr_correct,
    baseline_als,
    correct_baseline,
    penetration_depth,
    smooth,
    smooth_spectrum,
)
from .report import AnalysisResult, figure_to_png, generate_pdf

__version__ = "0.1.0"

__all__ = [
    "analysis",
    "preprocessing",
    "viz",
    "io",
    "constants",
    "report",
    "parsers",
    "data_model",
    "Spectrum",
    "read_spectrum",
    "parse_text",
    "parse_csv_xlsx",
    "baseline_als",
    "correct_baseline",
    "smooth",
    "smooth_spectrum",
    "atr_correct",
    "penetration_depth",
    "detect_peaks",
    "get_assignment",
    "band_integral",
    "band_ratio",
    "identify_sample",
    "figure_to_png",
    "generate_pdf",
    "AnalysisResult",
    "load_band_ratios",
    "load_drx_phases",
    "match_phases",
    "compute_named_ratio",
    "detect_onsets",
]
