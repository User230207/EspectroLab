"""Multi-technique dispatch for EspectroLab.

Each supported technique has a backend that describes:
  * the x-axis unit / label,
  * the y-axis (signal) label and default scale,
  * the default preprocessing pipeline,
  * whether FTIR-specific transforms (transmittance/ATR) apply.

The core library (io.Spectrum, preprocessing, analysis.detect_peaks, viz)
is technique-agnostic where possible; the backend only supplies the
metadata and technique-specific defaults so the UI can adapt.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TechniqueBackend:
    """Describes one supported measurement technique."""

    key: str
    name: str
    x_label: str = "Número de Onda (cm⁻¹)"
    y_label: str = "Absorbância (u.a.)"
    # FTIR only: signal derived from transmittance; others use raw intensity.
    ftir_like: bool = False
    # Default preprocessing flags (used to seed the UI controls).
    default_baseline: bool = False
    default_atr: bool = False
    default_smooth: bool = False
    # Spectral range used for trimming / axis limits (cm⁻¹ unless noted).
    x_min: float = 400.0
    x_max: float = 4000.0
    # Peak-detection defaults. FTIR works in absorbance (~0..1) so a small
    # absolute prominence is fine; intensity techniques (Raman/DRX/TGA) use
    # much larger absolute thresholds to avoid marking noise as peaks.
    default_prominence: float = 0.02
    prominence_range: tuple[float, float] = (0.001, 0.5)
    # Default scale for the raw intensity column (see io.KNOWN_SCALES).
    default_scale: str | None = None
    # Reader formats this technique can ingest (registry keys).
    importers: tuple[str, ...] = ("csv", "txt", "xlsx")
    # Analysis capabilities advertised by the technique (for discovery/UI).
    analysis: tuple[str, ...] = ("peak_detection",)
    # Scientific caveat: the backend declares what an automated result
    # means, so the UI can show it as an inference, not a truth.
    validation_notes: str = ""
    note: str = ""


# Registry of supported techniques. Add new ones here.
BACKENDS: dict[str, TechniqueBackend] = {
    "ftir": TechniqueBackend(
        key="ftir",
        name="FTIR (Infravermelho)",
        x_label="Número de Onda (cm⁻¹)",
        y_label="Absorbância (u.a.)",
        ftir_like=True,
        default_baseline=False,
        default_atr=False,
        default_smooth=False,
        x_min=500.0,
        x_max=4000.0,
        default_prominence=0.02,
        prominence_range=(0.001, 0.5),
        default_scale="absorbance",
        importers=("csv", "txt", "xlsx"),
        analysis=("peak_detection", "band_ratios", "integration"),
        validation_notes="Razões de banda FTIR são semi-quantitativas.",
        note="Absorbância derivada de transmitância; suporta correção ATR.",
    ),
    "raman": TechniqueBackend(
        key="raman",
        name="Raman",
        x_label="Raman shift (cm⁻¹)",
        y_label="Intensidade (cps)",
        ftir_like=False,
        default_baseline=False,
        default_atr=False,
        default_smooth=False,
        x_min=100.0,
        x_max=4000.0,
        default_prominence=25.0,
        prominence_range=(1.0, 100.0),
        default_scale="absorbance",
        importers=("csv", "txt", "xlsx", "wdf"),
        analysis=("peak_detection", "fluorescence_correction"),
        validation_notes="Baseline de fluorescência não é aplicado por padrão.",
        note="Intensidade de espalhamento; ajuste a proeminência conforme o ruído.",
    ),
    "drx": TechniqueBackend(
        key="drx",
        name="DRX (Difração de Raios-X)",
        x_label="2θ (°)",
        y_label="Contagem (cps)",
        ftir_like=False,
        default_baseline=False,
        default_atr=False,
        default_smooth=False,
        x_min=5.0,
        x_max=90.0,
        default_prominence=100.0,
        prominence_range=(10.0, 1000.0),
        default_scale=None,
        importers=("csv", "txt", "xlsx", "xy", "xrdml", "cif"),
        analysis=("peak_detection", "phase_matching"),
        validation_notes="Matching de fases é inferência (score/confiança), não verdade experimental.",
        note="Eixo em 2θ; picos revelam fases cristalinas.",
    ),
    "tga": TechniqueBackend(
        key="tga",
        name="TGA (Análise Termogravimétrica)",
        x_label="Temperatura (°C)",
        y_label="Massa (%)",
        ftir_like=False,
        default_baseline=False,
        default_atr=False,
        default_smooth=True,
        x_min=25.0,
        x_max=1000.0,
        default_prominence=0.05,
        prominence_range=(0.005, 0.5),
        default_scale=None,
        importers=("csv", "txt", "xlsx"),
        analysis=("onset_detection", "mass_loss"),
        validation_notes="Eventos térmicos são detectados por algoritmo (DTG), sujeitos a critério de onset e suavização.",
        note="Perda de massa vs temperatura; suavização recomendada antes da derivada.",
    ),
}


def get_backend(technique: str) -> TechniqueBackend:
    """Return the backend for a technique key (defaults to FTIR)."""
    return BACKENDS.get(technique, BACKENDS["ftir"])


def available_techniques() -> list[TechniqueBackend]:
    """List of supported technique backends."""
    return list(BACKENDS.values())
