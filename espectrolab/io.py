"""Input/output for FTIR spectra.

Reading, format detection, unit normalization, and validation are
centralized here. The rest of the library never needs to know whether a
file came from a CSV export, a pasted table, or a spreadsheet: every
parser converges on a single internal representation:

    Spectrum
        .wavenumber : 1D np.ndarray of float, cm⁻¹, DESCENDING order
        .intensity  : 1D np.ndarray of float, raw measured value
        .scale      : one of {"percent","fraction","absorbance"}
        .metadata   : dict with provenance + observed bounds

Normalization (percent transmittance -> transmittance 0..1 -> absorbance)
is applied here so that downstream code always works in physically
meaningful units. The chosen scale is recorded so an analysis is
reproducible from raw data + parameters.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import WN_MAX, WN_MIN

logger = logging.getLogger(__name__)

# Acceptable scales for the raw intensity column.
KNOWN_SCALES = ("percent", "fraction", "absorbance")


def _unit_from_label(label: str) -> str:
    """Extract the unit from a label like 'Raman shift (cm⁻¹)' -> 'cm⁻¹'."""
    import re as _re

    m = _re.search(r"\(([^()]*)\)\s*$", label)
    return m.group(1).strip() if m else ""


def _qty_from_label(label: str) -> str:
    """Quantity name: text before the parenthesized unit (lower-cased)."""
    import re as _re

    m = _re.search(r"\(([^()]*)\)\s*$", label)
    qty = label[: m.start()].strip() if m else label.strip()
    return qty.lower()


@dataclass
class Axis:
    """Physical meaning of the x-axis (independent variable).

    Stored explicitly so the library knows *scientifically* what the data
    represents (wavenumber vs 2θ vs temperature), not just a label string.
    """

    quantity: str = "wavenumber"
    unit: str = "cm⁻¹"


@dataclass
class Signal:
    """Physical meaning of the y-axis / measured signal."""

    quantity: str = "absorbance"
    unit: str = "AU"


@dataclass
class Spectrum:
    """Internal, analysis-ready representation of a single spectrum.

    For FTIR the intensity column carries transmittance/absorbance and the
    ``transmittance`` / ``absorbance`` properties apply the physical
    transform. For other techniques (Raman, DRX, TGA) the intensity column
    is the measured signal directly and ``signal`` returns it as-is.

    The ``axis`` and ``signal_meta`` fields make the physical meaning
    explicit (see :class:`Axis` / :class:`Signal`); they are populated from
    the technique's backend when not supplied, so existing call sites keep
    working unchanged.
    """

    wavenumber: np.ndarray
    intensity: np.ndarray
    scale: str = "absorbance"
    technique: str = "ftir"
    metadata: dict = field(default_factory=dict)
    axis: Axis = field(default_factory=Axis)
    signal_meta: Signal = field(default_factory=Signal)

    def __post_init__(self) -> None:
        self.wavenumber = np.asarray(self.wavenumber, dtype=float)
        self.intensity = np.asarray(self.intensity, dtype=float)
        if self.wavenumber.shape != self.intensity.shape:
            raise ValueError("wavenumber and intensity must have the same shape")
        if self.wavenumber.size == 0:
            raise ValueError("spectrum is empty")
        if self.scale not in KNOWN_SCALES:
            raise ValueError(
                f"scale must be one of {KNOWN_SCALES}, got {self.scale!r}"
            )
        # Populate physical meaning from the technique backend when the
        # caller relied on defaults. FTIR defaults already match.
        if self.technique != "ftir" and self.axis.quantity == "wavenumber":
            from .techniques import get_backend

            be = get_backend(self.technique)
            self.axis = Axis(quantity=_qty_from_label(be.x_label), unit=_unit_from_label(be.x_label))
            self.signal_meta = Signal(quantity=_qty_from_label(be.y_label), unit=_unit_from_label(be.y_label))

    @property
    def signal(self) -> np.ndarray:
        """The analytic y-values used for plotting/peak detection.

        FTIR: absorbance (A = -log10 T). Other techniques: raw intensity.
        """
        if self.technique == "ftir":
            return self.absorbance
        return self.intensity

    @property
    def transmittance(self) -> np.ndarray:
        """Transmittance in the 0..1 range.

        Invalid raw values (T <= 0, i.e. no detectable signal / detector
        overflow) are returned as NaN rather than forced to a floor, so they
        do not masquerade as absorbance bands after the -log10 transform.
        """
        if self.scale == "percent":
            t = self.intensity / 100.0
        elif self.scale == "fraction":
            t = self.intensity
        else:  # absorbance -> transmittance
            t = 10.0 ** (-self.intensity)
        t = np.where(t > 0, t, np.nan)
        return t

    @property
    def absorbance(self) -> np.ndarray:
        """Absorbance (A = -log10 T). Invalid T (<=0) yields NaN."""
        t = self.transmittance
        with np.errstate(divide="ignore"):
            a = -np.log10(t)
        return a

    @property
    def df(self) -> pd.DataFrame:
        """Convenience DataFrame with raw + derived columns.

        FTIR keeps the historical column names (Wavenumber / Transmitancia
        / Absorbancia). Other techniques get technique-appropriate labels
        from ``axis`` / ``signal_meta`` so the exported CSV is meaningful
        (e.g. Temperatura / Massa for TGA).
        """
        order = np.argsort(self.wavenumber)[::-1]
        if self.technique == "ftir":
            return pd.DataFrame(
                {
                    "Wavenumber": self.wavenumber[order],
                    "Trans_raw": self.intensity[order],
                    "Transmitancia": self.transmittance[order],
                    "Absorbancia": self.absorbance[order],
                }
            )
        xq = self.axis.quantity or "x"
        yq = self.signal_meta.quantity or "y"
        xunit = f" ({self.axis.unit})" if self.axis.unit else ""
        yunit = f" ({self.signal_meta.unit})" if self.signal_meta.unit else ""
        return pd.DataFrame(
            {
                f"{xq.title()}{xunit}": self.wavenumber[order],
                f"{yq.title()}{yunit}": self.signal[order],
            }
        )

    def trim(self, wn_min: float = WN_MIN, wn_max: float = WN_MAX) -> Spectrum:
        """Return a copy restricted to [wn_min, wn_max] cm⁻¹."""
        mask = (self.wavenumber >= wn_min) & (self.wavenumber <= wn_max)
        return Spectrum(
            wavenumber=self.wavenumber[mask],
            intensity=self.intensity[mask],
            scale=self.scale,
            technique=self.technique,
            metadata=dict(self.metadata),
            axis=self.axis,
            signal_meta=self.signal_meta,
        )


def _scale_from_data(values: np.ndarray) -> str:
    """Safely infer the scale of raw intensity values.

    Strategy (conservative, documented):
      * max > 2.0            -> percent transmittance (e.g. 0..100)
      * all within 0..1      -> fraction transmittance (0..1)
      * otherwise            -> absorbance (may be negative for T>1)

    A spectrum whose values sit in 0..0.5 could be *either* low
    transmittance or high absorbance. We treat 0..1 as transmittance
    fraction; this is the less destructive default (it never produces an
    impossible transmittance > 1) and is logged for auditability. Explicit
    ``scale=`` always overrides inference.
    """
    vmax = float(np.nanmax(values))
    vmin = float(np.nanmin(values))
    if vmax > 2.0:
        return "percent"
    if vmin >= 0.0 and vmax <= 1.0:
        return "fraction"
    return "absorbance"


def _build_spectrum(wavenumber: np.ndarray, intensity: np.ndarray,
                    scale: str | None, source: str,
                    technique: str = "ftir",
                    raw_bytes: bytes | None = None) -> Spectrum:
    intensity = np.asarray(intensity, dtype=float)
    wavenumber = np.asarray(wavenumber, dtype=float)
    if scale is None:
        scale = _scale_from_data(intensity)
        logger.info("Inferred scale=%s for %s", scale, source)
    else:
        if scale not in KNOWN_SCALES:
            raise ValueError(f"scale must be one of {KNOWN_SCALES}, got {scale!r}")
        logger.info("Using explicit scale=%s for %s", scale, source)
    # Trim to the spectral range appropriate for the technique (not the global
    # FTIR range), so e.g. Raman/DRX data are not clipped to 500-4000.
    from .techniques import get_backend
    be = get_backend(technique)
    metadata = {
        "source": source,
        "scale": scale,
        "technique": technique,
        "n_points": int(wavenumber.size),
        "wn_min": float(wavenumber.min()),
        "wn_max": float(wavenumber.max()),
    }
    if raw_bytes is not None:
        import hashlib

        metadata["raw_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    spec = Spectrum(
        wavenumber=wavenumber,
        intensity=intensity,
        scale=scale,
        technique=technique,
        metadata=metadata,
    )
    return spec.trim(wn_min=be.x_min, wn_max=be.x_max)


def parse_text(text: str, scale: str | None = None,
               source: str = "text", technique: str = "ftir") -> Spectrum:
    """Parse whitespace/comma/semicolon separated ``wn<sep>value`` lines.

    Comment lines (starting with ``#``) and blank lines are ignored.
    """
    rows: list[tuple[float, float]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"[\s,;]+\s*", line)
        if len(parts) < 2:
            continue
        try:
            wn = float(parts[0].replace(",", "."))
            val = float(parts[1].replace(",", "."))
        except ValueError:
            continue
        rows.append((wn, val))
    if not rows:
        raise ValueError("No valid numeric wn/value pairs found in text.")
    wn, val = zip(*rows, strict=True)
    return _build_spectrum(np.array(wn), np.array(val), scale, source,
                           technique, raw_bytes=text.encode("utf-8"))


def parse_csv_xlsx(file_content: bytes, file_type: str,
                   scale: str | None = None, source: str = "file",
                   technique: str = "ftir") -> Spectrum:
    """Parse CSV/TXT/XLSX bytes into a Spectrum.

    For CSV/TXT, encoding and delimiter are auto-detected. The first two
    numeric columns are taken as (wavenumber, intensity).
    """
    file_type = file_type.lower()
    if file_type in ("csv", "txt"):
        raw_text = None
        for enc in ("utf-8", "latin-1", "cp1252", "iso-8859-1"):
            try:
                raw_text = file_content.decode(enc)
                logger.debug("Decoded %s as %s", source, enc)
                break
            except Exception:
                continue
        if raw_text is None:
            raise ValueError("Could not decode file as text.")

        numeric_lines = [
            ln.strip() for ln in raw_text.splitlines()
            if ln.strip() and re.match(r"^[-+]?\d", ln.strip())
        ]
        if not numeric_lines:
            raise ValueError("No numeric lines found in file.")

        sample = numeric_lines[:10]
        commas = sum(line.count(",") for line in sample) / max(len(sample), 1)
        # If values use comma as decimal separator, normalize to dot.
        if commas > 1.5:
            numeric_lines = [re.sub(r"(\d),(\d)", r"\1.\2", line) for line in numeric_lines]

        sep_priority = ";" if any(";" in line for line in sample) else (
            "\t" if any("\t" in line for line in sample) else ("," if commas <= 1.5 else r"\s+")
        )
        separators = [sep_priority] + [s for s in [",", "\t", ";", r"\s+"] if s != sep_priority]

        df = None
        for sep in separators:
            try:
                tmp = pd.read_csv(
                    io.StringIO("\n".join(numeric_lines)),
                    sep=sep, header=None, on_bad_lines="skip",
                    engine="python", decimal=".",
                )
                tmp = tmp.apply(pd.to_numeric, errors="coerce")
                tmp = tmp.dropna(axis=1, how="all").dropna(how="all")
                if tmp.shape[1] >= 2 and len(tmp) >= 2:
                    df = tmp.iloc[:, :2].copy()
                    df.columns = ["Wavenumber", "Intensity"]
                    break
            except Exception as e:  # noqa: BLE001
                logger.debug("Separator %r failed: %s", sep, e)
                continue
        if df is None or df.empty:
            raise ValueError("Could not extract a valid 2-column table.") from None
        return _build_spectrum(
            df["Wavenumber"].to_numpy(), df["Intensity"].to_numpy(), scale, source,
            technique, raw_bytes=file_content,
        )

    if file_type == "xlsx":
        try:
            from io import BytesIO
            raw = pd.read_excel(BytesIO(file_content), header=None, engine="openpyxl")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"Failed to read XLSX: {e}") from e
        numeric_cols = [
            c for c in raw.columns
            if pd.to_numeric(raw[c], errors="coerce").notna().sum() >= 5
        ]
        if len(numeric_cols) < 2:
            raise ValueError("Fewer than 2 numeric columns in XLSX.")
        df = raw[numeric_cols[:2]].apply(pd.to_numeric, errors="coerce").dropna()
        return _build_spectrum(
            df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy(), scale, source,
            technique, raw_bytes=file_content,
        )

    raise ValueError(f"Unsupported file type: {file_type!r}")


def parse_xy(file_content: bytes, source: str = "upload", scale: str | None = None,
             technique: str = "drx") -> Spectrum:
    """Parse an XRD ``.xy`` file into a Spectrum (technique-aware).

    XRD ``.xy`` files are two numeric columns (2θ, intensity) optionally
    preceded by comment lines (starting with ``#``, ``!`` or ``;``). They
    may use any whitespace or comma separator and comma/mixed decimal
    separators. The columns are labelled ``"2theta"`` / ``"Intensity"``.
    """
    raw_text = None
    for enc in ("utf-8", "latin-1", "cp1252", "iso-8859-1"):
        try:
            raw_text = file_content.decode(enc)
            break
        except Exception:
            continue
    if raw_text is None:
        raise ValueError("Could not decode .xy file as text.")

    numeric_lines = [
        ln.strip() for ln in raw_text.splitlines()
        if ln.strip() and not ln.strip().startswith(("#", "!", ";"))
        and re.match(r"^[-+]?\d", ln.strip())
    ]
    if not numeric_lines:
        raise ValueError("No numeric data lines found in .xy file.")

    sample = numeric_lines[:10]
    commas = sum(line.count(",") for line in sample) / max(len(sample), 1)
    if commas > 1.5:
        numeric_lines = [re.sub(r"(\d),(\d)", r"\1.\2", line) for line in numeric_lines]

    sep_priority = ";" if any(";" in line for line in sample) else (
        "\t" if any("\t" in line for line in sample) else ("," if commas <= 1.5 else r"\s+")
    )
    separators = [sep_priority] + [s for s in [",", "\t", ";", r"\s+"] if s != sep_priority]

    df = None
    for sep in separators:
        try:
            tmp = pd.read_csv(
                io.StringIO("\n".join(numeric_lines)),
                sep=sep, header=None, on_bad_lines="skip",
                engine="python", decimal=".",
            )
            tmp = tmp.apply(pd.to_numeric, errors="coerce")
            tmp = tmp.dropna(axis=1, how="all").dropna(how="all")
            if tmp.shape[1] >= 2 and len(tmp) >= 2:
                df = tmp.iloc[:, :2].copy()
                df.columns = ["2theta", "Intensity"]
                break
        except Exception as e:  # noqa: BLE001
            logger.debug("Separator %r failed: %s", sep, e)
            continue
    if df is None or df.empty:
        raise ValueError("Could not extract a valid 2-column table from .xy.")
    return _build_spectrum(
        df["2theta"].to_numpy(), df["Intensity"].to_numpy(), scale, source,
        technique, raw_bytes=file_content,
    )


def read_spectrum(path: str | Path, scale: str | None = None,
                  file_type: str | None = None, technique: str = "ftir") -> Spectrum:
    """Read a spectrum from a file path (csv/txt/xlsx).

    Raw files are treated as immutable: this function only reads them and
    never writes back. The original file is the source of truth.
    """
    p = Path(path)
    ft = file_type or p.suffix.lstrip(".").lower()
    data = p.read_bytes()
    return parse_csv_xlsx(data, ft, scale=scale, source=str(p), technique=technique)


def parse_tga(file_content: bytes, source: str = "upload", scale: str | None = None,
              technique: str = "tga") -> Spectrum:
    """Parse a TGA CSV into a Spectrum (technique-aware).

    TGA exports (e.g. the simulated ``analise_TGA_polimero_carga.csv``)
    carry several columns: Time, Temperature, Mass (mg), Mass (%),
    DTG, ... The *analysis* columns are Temperature (°C) and Mass (%),
    which differ from the first two numeric columns. This reader selects
    them by header name when available, falling back to the conventional
    (temperature, mass%) layout, so the generic two-column parser is not
    used for TGA.
    """
    raw_text = None
    for enc in ("utf-8", "latin-1", "cp1252", "iso-8859-1"):
        try:
            raw_text = file_content.decode(enc)
            break
        except Exception:
            continue
    if raw_text is None:
        raise ValueError("Could not decode TGA file as text.")

    lines = raw_text.splitlines()
    # Detect a header row (any non-numeric first cell).
    header = None
    data_start = 0
    if lines and not re.match(r"^\s*[-+]?\d", lines[0].strip()):
        header = [c.strip().lower() for c in re.split(r"[;,]+", lines[0])]
        data_start = 1

    if header is not None:
        def _col(*names: str) -> int | None:
            for nm in names:
                for j, h in enumerate(header):
                    if nm in h:
                        return j
            return None

        # Prefer the mass-% column over raw mass (mg), which also contains
        # the substring "mass", so search the percent form first.
        ti = _col("temperatura", "temp", "temperature")
        mi = _col("massa %", "mass %", "massa_%", "mass_%", "massa", "mass")
        if ti is not None and mi is not None:
            # Field separator: PT-BR exports use ';' (with ',' decimal),
            # EN-US use ',' or whitespace (with '.' decimal). Decide from the
            # first data line so numbers are not split on the decimal comma.
            first_data = next((ln for ln in lines[data_start:] if ln.strip()), "")
            sep = ";" if ";" in first_data else None
            rows: list[list[float]] = []
            for ln in lines[data_start:]:
                if not ln.strip():
                    continue
                if sep == ";":
                    # PT-BR: ';' separates fields, ',' is the decimal mark.
                    parts = ln.split(";")
                    dec_replace = ","
                else:
                    parts = re.split(r"[,\s]+", ln.strip())
                    dec_replace = ""  # '.' already decimal; nothing to replace
                try:
                    rows.append([
                        float(parts[ti].replace(dec_replace, ".")) if dec_replace
                        else float(parts[ti]),
                        float(parts[mi].replace(dec_replace, ".")) if dec_replace
                        else float(parts[mi]),
                    ])
                except (ValueError, IndexError):
                    continue
            if rows:
                wn, val = zip(*rows, strict=True)
                # Mass % is NOT transmittance, so force scale="absorbance"
                # (meaning "do not convert") to avoid _scale_from_data
                # inferring "percent" from the 0..100 range and mangling
                # the values through the 10**(-x) transform.
                return _build_spectrum(
                    np.array(wn), np.array(val), "absorbance", source,
                    technique, raw_bytes=file_content,
                )

    # Fallback: two-column (temperature, mass%); same scale note applies.
    spec = parse_csv_xlsx(file_content, "csv", scale="absorbance",
                          source=source, technique=technique)
    spec.metadata["parser_fallback"] = True
    return spec
