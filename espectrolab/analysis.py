"""Scientific analysis of FTIR spectra.

Peak detection, band assignment, band integrals, and the qualitative
sample-identification heuristic live here. Functions operate on the
internal :class:`~espectrolab.io.Spectrum` / its derived arrays so the
same code serves the Streamlit app, notebooks, and the test suite.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .constants import BAND_ASSIGNMENTS, REFERENCE_SPECTRA
from .io import Spectrum

logger = logging.getLogger(__name__)

# numpy 2.x renamed trapz -> trapezoid; support both.
_trapz = getattr(np, "trapezoid", None) or np.trapz

# ── Band assignment ──────────────────────────────────────────────────────


def get_assignment(wn: float) -> str:
    """Return the chemical assignment for a wavenumber (cm⁻¹).

    If multiple ranges match, the narrowest matching range wins. Returns
    "Fingerprint / others" when nothing matches.
    """
    matches = []
    for (low, high), label in BAND_ASSIGNMENTS.items():
        lo, hi = min(low, high), max(low, high)
        if lo <= wn <= hi:
            matches.append((hi - lo, label))
    if not matches:
        return "Fingerprint / others"
    matches.sort(key=lambda x: x[0])
    return matches[0][1]


# ── Peak detection ───────────────────────────────────────────────────────


def detect_peaks(spec: Spectrum, prominence_min: float = 0.02,
                 distance_min: int = 10) -> pd.DataFrame:
    """Detect peaks on absorbance.

    Parameters
    ----------
    spec : Spectrum
        Must be in absorbance scale (baseline correction is the caller's
        responsibility; raw absorbance is used as-is).
    prominence_min : float
        Minimum prominence of a peak in absorbance units.
    distance_min : int
        Minimum horizontal distance (in points) between peaks.

    Returns
    -------
    pd.DataFrame
        Columns: Wavenumber, Absorbancia, Transmitancia, Prominence,
        Ligacao. Empty (with those columns) when no peaks are found.
    """
    y = spec.signal
    wn = spec.wavenumber
    # find_peaks cannot handle NaN; replace invalid points with a very low
    # value so they are never detected as peaks, then filter the results.
    y_clean = np.where(np.isnan(y), -np.inf, y)
    idx, props = find_peaks(y_clean, prominence=prominence_min, distance=distance_min)
    idx = idx[~np.isnan(wn[idx])]
    if len(idx) == 0:
        return pd.DataFrame(columns=[
            "Wavenumber", "Absorbancia", "Transmitancia", "Prominence", "Ligacao"
        ])
    peaks = pd.DataFrame({
        "Wavenumber": wn[idx],
        "Absorbancia": y[idx],
        "Transmitancia": spec.transmittance[idx],
        "Prominence": props["prominences"],
    })
    peaks["Ligacao"] = peaks["Wavenumber"].apply(get_assignment)
    return peaks.sort_values("Wavenumber", ascending=False).reset_index(drop=True)


# ── Band integrals ───────────────────────────────────────────────────────
# Integrals are computed by trapezoidal rule over a wavenumber window.
# Because FTIR data are usually stored descending in wavenumber, the
# integration handles either direction; area is returned as a signed
# magnitude (non-negative for an absorption band in absorbance). Wavenumber
# is the integration variable, so the unit is cm⁻¹ (area under A vs ν).


def band_integral(spec: Spectrum, wn_lo: float, wn_hi: float) -> float:
    """Trapezoidal integral of absorbance over [wn_lo, wn_hi] cm⁻¹.

    A synthetic Gaussian band of known area can be used to validate this
    (see tests/test_analysis.py).
    """
    wn = spec.wavenumber
    y = spec.absorbance
    mask = (wn >= min(wn_lo, wn_hi)) & (wn <= max(wn_lo, wn_hi))
    if mask.sum() < 2:
        return float("nan")
    w = wn[mask]
    a = y[mask]
    # Sort ascending for a well-defined integral regardless of input order.
    order = np.argsort(w)
    return float(_trapz(a[order], w[order]))


# ── Band ratios ──────────────────────────────────────────────────────────


def band_ratio(spec: Spectrum, num_window: tuple[float, float],
               den_window: tuple[float, float]) -> float:
    """Ratio of max absorbance in ``num_window`` to max in ``den_window``.

    Used for quantitative comparisons such as A1720/A1530 (urethane
    C=O vs urea N–H) in PU systems.
    """
    def _max_in(window):
        lo, hi = min(window), max(window)
        mask = (spec.wavenumber >= lo) & (spec.wavenumber <= hi)
        sub = spec.absorbance[mask]
        return float(np.nanmax(sub)) if sub.size else float("nan")

    n = _max_in(num_window)
    d = _max_in(den_window)
    if np.isnan(n) or np.isnan(d) or d == 0:
        return float("nan")
    return n / d


# ── Named band ratios (extensible library) ───────────────────────────────

_BAND_RATIOS_PATH = Path(__file__).parent / "data" / "band_ratios.json"


def load_band_ratios(path: str | Path | None = None) -> dict:
    """Load the named band-ratio library from JSON.

    Returns a dict keyed by ``id`` with each entry's ``name``, ``description``,
    ``num``/``den`` windows (cm⁻¹), and ``metric`` (``peak`` or ``area``).
    Pass a custom ``path`` to use your own ratio library.
    """
    p = Path(path) if path else _BAND_RATIOS_PATH
    with open(p, encoding="utf-8") as fh:
        data = json.load(fh)
    return {r["id"]: r for r in data["ratios"]}


def compute_named_ratio(spec: Spectrum, ratio: dict,
                        method: str | None = None) -> float:
    """Compute a named ratio for ``spec``.

    ``ratio`` is one entry from :func:`load_band_ratios` (a dict with ``num``,
    ``den`` windows and a ``metric``). ``method`` overrides the entry's
    ``metric`` (``peak`` = max absorbance, ``area`` = band integral).
    """
    metric = method or ratio.get("metric", "peak")
    num = tuple(ratio["num"])
    den = tuple(ratio["den"])
    if metric == "area":
        n = band_integral(spec, *num)
        d = band_integral(spec, *den)
    else:  # peak (max absorbance)
        def _max_in(window):
            lo, hi = min(window), max(window)
            mask = (spec.wavenumber >= lo) & (spec.wavenumber <= hi)
            sub = spec.absorbance[mask]
            return float(np.nanmax(sub)) if sub.size else float("nan")
        n = _max_in(num)
        d = _max_in(den)
    if np.isnan(n) or np.isnan(d) or d == 0:
        return float("nan")
    return n / d
# HEURISTIC ONLY. Matches detected peak positions against reference band
# lists within a tolerance. It does NOT use intensity, width, or
# library searching, and therefore can misclassify. Treat its output as a
# hypothesis to be confirmed by a domain expert.


def identify_sample(peaks: pd.DataFrame,
                    tolerance: float = 30.0) -> dict:
    """Return the most similar reference spectrum and all scores.

    Score for a reference = (#matched reference bands) / (#reference bands).
    A reference band is "matched" if any detected peak lies within
    ``tolerance`` cm⁻¹ of it.
    """
    if peaks is None or peaks.empty:
        return {}
    wns = set(peaks["Wavenumber"].values)
    scores: dict[str, float] = {}
    for name, info in REFERENCE_SPECTRA.items():
        hits = 0
        for band_ref in info["bands"]:
            if any(abs(wn - band_ref) <= tolerance for wn in wns):
                hits += 1
        scores[name] = hits / max(len(info["bands"]), 1)
    best = max(scores, key=scores.get)
    return {
        "best": best,
        "score": scores[best],
        "scores": scores,
        "description": REFERENCE_SPECTRA[best]["description"],
    }


def match_phases(peaks: pd.DataFrame, references: dict | None = None,
                 tolerance: float = 0.6) -> dict:
    """Heuristic phase matching for XRD (or any peak-list technique).

    Given detected peaks (column ``Wavenumber`` holds the diffraction angle,
    e.g. 2θ in degrees), compare against a reference library of known phases
    and return a ranked confidence score per phase.

    Score for a phase = (#reference peaks matched by a detected peak) /
    (#reference peaks). A reference peak is matched if any detected peak lies
    within ``tolerance`` (degrees 2θ) of it.

    IMPORTANT: this is an *inference* — peaks alone cannot prove a phase
    (polymorphs, overlaps, and strain shift positions). Results must be
    confirmed by a domain expert; they are never experimental truth.

    Parameters
    ----------
    peaks : pd.DataFrame
        Detected peaks with a ``Wavenumber`` column (2θ in degrees here).
    references : dict | None
        Library of phases; if None, loads ``data/drx_phases.json``.
    tolerance : float
        Matching window in degrees 2θ.
    """
    if references is None:
        references = load_drx_phases()
    if peaks is None or peaks.empty:
        return {"matches": [], "warning": "No peaks detected."}
    obs = set(float(v) for v in peaks["Wavenumber"].values)
    results = []
    for key, info in references.items():
        ref_peaks = info.get("peaks_2theta", [])
        if not ref_peaks:
            continue
        hits = sum(
            1 for rp in ref_peaks
            if any(abs(rp - op) <= tolerance for op in obs)
        )
        score = hits / max(len(ref_peaks), 1)
        results.append({
            "key": key,
            "name": info.get("name", key),
            "formula": info.get("formula", ""),
            "matched": hits,
            "total": len(ref_peaks),
            "score": score,
        })
    results.sort(key=lambda r: r["score"], reverse=True)
    return {
        "matches": results,
        "warning": ("Matching por posição de pico é inferência (não prova a "
                    "fase). Confirmar com especialista / Rietveld."),
    }


def load_drx_phases() -> dict:
    """Load the bundled DRX reference-phase library (approximate)."""
    try:
        import json
        import pathlib

        p = pathlib.Path(__file__).parent / "data" / "drx_phases.json"
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not load DRX phase library: %s", e)
        return {}


# ── TGA: mass-loss event (onset) detection ────────────────────────────────
# TGA curves are *decreasing* in mass with temperature. A decomposition
# event is a step down in mass; its rate peaks at the DTG maximum (-dm/dT).
# We locate DTG maxima, then estimate the onset temperature by the
# tangent-intersection method: the tangent at the DTG peak, extended back
# to the pre-event mass baseline. This is the standard TGA convention
# (onset, not peak, marks the start of degradation).


def detect_onsets(spec: Spectrum, prominence_min: float = 2.0,
                  distance_min: int = 10,
                  min_mass_loss: float = 2.0) -> pd.DataFrame:
    """Detect TGA mass-loss events (onsets) from a temp/mass% Spectrum.

    Parameters
    ----------
    spec : Spectrum
        TGA spectrum (technique="tga"); ``wavenumber`` carries temperature
        in °C and ``signal`` carries mass in %.
    prominence_min : float
        Minimum prominence of a DTG peak (%/°C). Filters noise.
    distance_min : int
        Minimum horizontal distance (points) between DTG peaks.
    min_mass_loss : float
        Minimum mass loss (percentage points) between the pre-event and
        post-event plateaus for an event to be kept. Discards shallow
        wiggles / noise so only the significant decomposition steps
        (the "brusque" drops) remain in the table.

    Returns
    -------
    pd.DataFrame
        Columns: Temperatura (°C, onset), Massa_Inicial (%),
        Temperatura_Pico_DTG (°C), Perda_Massa (%), Prominence.
        Empty (with those columns) when no events are found.

    IMPORTANT: onsets are an *inference* from the curve shape and the
    chosen prominence; they are not experimental truth. Confirm by a
    domain expert.
    """
    T = np.asarray(spec.wavenumber, dtype=float)
    m = np.asarray(spec.signal, dtype=float)
    order = np.argsort(T)
    T = T[order]
    m = m[order]
    # numeric derivative dm/dT (per °C); negative during decomposition
    dmdt = np.gradient(m, T)
    dtg = -dmdt  # positive peaks at mass-loss events
    dtg_clean = np.where(np.isnan(dtg), -np.inf, dtg)
    idx, props = find_peaks(dtg_clean, prominence=prominence_min,
                            distance=distance_min)
    if len(idx) == 0:
        return pd.DataFrame(columns=[
            "Temperatura", "Massa_Inicial", "Temperatura_Pico_DTG",
            "Perda_Massa", "Prominence"])
    n = len(T)
    # Sort peaks ascending in temperature for sequential baseline tracking.
    order_pk = np.argsort(idx)
    idx_sorted = idx[order_pk]
    prom_sorted = np.array(props["prominences"])[order_pk]
    rows = []
    for k, pk in enumerate(idx_sorted):
        # Pre-event baseline: stable mass just before the DTG peak.
        lo = max(0, pk - max(distance_min * 4, 30))
        base_pre = float(np.mean(m[lo:pk]))
        # Post-event baseline: mass at the start of the NEXT event (the
        # plateau between two steps), or the final mass if this is the last.
        if k + 1 < len(idx_sorted):
            end = idx_sorted[k + 1]
        else:
            end = n - 1
        base_pos = float(m[end])
        slope = dmdt[pk]  # negative at a loss event
        loss = base_pre - base_pos
        # Discard shallow events (noise / minor wiggles) so the table only
        # reports the significant "brusque" decomposition steps.
        if loss < min_mass_loss:
            continue
        if slope >= 0:
            T_onset = float(T[pk])
        else:
            # tangent at (T[pk], m[pk]) intersected with pre-event baseline
            T_onset = float(T[pk] - (m[pk] - base_pre) / slope)
            T_onset = min(max(T_onset, float(T[0])), float(T[pk]))
        rows.append({
            "Temperatura": T_onset,
            "Massa_Inicial": base_pre,
            "Temperatura_Pico_DTG": float(T[pk]),
            "Perda_Massa": loss,
            "Prominence": float(prom_sorted[k]),
        })
    return pd.DataFrame(rows).sort_values("Temperatura").reset_index(drop=True)
