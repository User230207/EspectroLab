"""Scientific constants and domain metadata for FTIR spectroscopy.

Centralizing these avoids "magic numbers" scattered across the codebase
and makes the spectral windows auditable for third parties.
"""

from __future__ import annotations

# ── Full mid-infrared spectral range (cm⁻¹) ──────────────────────────────
# WN_MIN/WN_MAX are the trimming bounds used by the data loader. Kept at
# the standard mid-IR limits; band assignments below 500 cm⁻¹ (e.g. some
# Cu–N / Cu–P / Fe–O features) are intentionally OUT of scope for this
# project's current configuration. Extend WN_MIN if such low-frequency
# bands are needed for a given study.
WN_MIN, WN_MAX = 500, 4000
SPECTRAL_RANGE = (WN_MIN, WN_MAX)

# Common atmospheric / interference regions worth documenting or masking.
CO2_REGION = (2380, 2300)       # atmospheric CO2
H2O_VAPOR_REGION = (1900, 1300) # broad H2O vapor (often masked)
H2O_LIQUID_REGION = (3650, 3000)  # O–H stretching of liquid water


# ── Band assignments (cm⁻¹ ranges -> chemical interpretation) ────────────
# Ranges are stored as (low, high). The dict is consulted by
# analysis.get_assignment() to label detected peaks. These are textbook
# mid-IR assignments for the PU / zeolite / copper systems studied here;
# they are heuristic aids, not a substitute for library matching.
BAND_ASSIGNMENTS: dict[tuple[float, float], str] = {
    (3700, 3200): "N–H / O–H (urethane/urea/hydroxyl)",
    (3000, 2800): "C–H (aliphatic CH₂ / CH₃)",
    (2280, 2250): "free NCO (isocyanate)",
    (1750, 1700): "C=O (ester / uretdione / PU)",
    (1680, 1600): "C=C / conjugated C=O (aromatic / urea)",
    (1550, 1500): "N–H (bend, amide II / urea)",
    (1480, 1400): "C–H (CH₂/CH₃ bend)",
    (1300, 1200): "C–O–C (ether / polyol)",
    (1150, 1000): "C–O (ether / alcohol / polyol)",
    (900, 700): "C–H (aromatic, out-of-plane)",
    (1100, 1000): "Si–O–Si (silicates / zeolite)",
    (900, 800): "Al–O (aluminosilicates / zeolite)",
    (650, 600): "Cu–O (copper oxides)",
    (550, 500): "Cu–P / Cu–I (phosphine/copper ligand)",
    (1050, 950): "P–O (phosphates / trimethylphosphine)",
    (480, 430): "Cu–N / Cu–Py (pyridine copper ligand)",
    (800, 700): "C–O (carbonates, CO₃²⁻)",
    (550, 450): "Fe–O (iron oxides)",
    (3500, 3000): "O–H (adsorbed water / minerals)",
    (1650, 1600): "H–O–H (hydration water)",
    (1450, 1400): "C–O (carbonates, CO₃²⁻)",
    (2380, 2300): "CO₂ (atmospheric)",
}

# ── Reference spectra for qualitative compound identification ───────────
# Each entry lists characteristic band positions (cm⁻¹) plus a display
# color. Used by analysis.identify_sample() as a similarity heuristic only.
REFERENCE_SPECTRA: dict[str, dict[str, object]] = {
    "PU Puro": {
        "bands": [3300, 2920, 2850, 1720, 1600, 1530, 1220, 1080],
        "description": "Polyurethane: N–H, C–H, C=O (urethane), N–H (amide II), C–O–C.",
        "color": "#e74c3c",
    },
    "Zeólita Clinoptilolita": {
        "bands": [3450, 1640, 1050, 790, 600, 470],
        "description": "Clinoptilolite: Si–O–Si (~1050), Al–O (~790), O–H water (~3450).",
        "color": "#2980b9",
    },
    "Complexo Cu(I)-Piridina": {
        "bands": [3050, 1600, 1480, 1440, 760, 700, 450],
        "description": "Cu(I)-Py: coordinated pyridine (~1600, ~1480) and Cu–N (~450).",
        "color": "#27ae60",
    },
    "Complexo Cu(I)-TMP": {
        "bands": [2980, 1300, 1160, 920, 750, 550],
        "description": "Cu(I)-Trimethylphosphine: P–C (~750), Cu–P (~550), P–O (~1160).",
        "color": "#8e44ad",
    },
    "PU + Zeólita": {
        "bands": [3350, 2920, 1720, 1530, 1050, 790, 470],
        "description": "PU+Zeolite: combination of PU and clinoptilolite.",
        "color": "#e67e22",
    },
    "PU + Complexo de Cobre": {
        "bands": [3300, 2920, 1720, 1600, 1530, 1480, 450],
        "description": "PU+Cu: PU bands modified by coordination with Cu(I).",
        "color": "#16a085",
    },
}

# Default palette for overlaying spectra in comparative plots.
SAMPLE_PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
]
