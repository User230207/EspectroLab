"""Extensible reader registry for experimental-data files.

The parser layer sits *before* the science core: its only job is to answer
"what raw numeric data exists in this file?", not "what does it mean?". The
technique backend answers the latter.

Today the built-in readers delegate to :mod:`espectrolab.io` (CSV/TXT/XLSX).
New instrument formats (CIF, XRDML, WDF, ...) plug in here without touching
the science engine, exactly as the project design requires.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..io import Spectrum

# A reader turns raw bytes + an explicit scale into a Spectrum. It does NOT
# decide the technique; the caller (or registry key) supplies it.
Reader = Callable[[bytes, str | None], Spectrum]


_REGISTRY: dict[str, Reader] = {}


@dataclass
class ReaderSpec:
    """Registered reader metadata (for discovery / docs)."""

    fmt: str
    description: str = ""
    reader: Reader | None = None
    extensions: list[str] = field(default_factory=list)


def register_reader(fmt: str, reader: Reader, *, extensions: list[str] | None = None,
                    description: str = "") -> None:
    """Register a reader for a file format key (e.g. 'csv', 'cif')."""
    _REGISTRY[fmt.lower()] = reader
    _SPECS[fmt.lower()] = ReaderSpec(
        fmt=fmt.lower(), description=description,
        reader=reader, extensions=extensions or [fmt.lower()],
    )


_SPECS: dict[str, ReaderSpec] = {}


def get_reader(fmt: str) -> Reader | None:
    """Return the registered reader for a format key, or None."""
    return _REGISTRY.get(fmt.lower())


def available_readers() -> list[ReaderSpec]:
    """List registered readers (for UI discovery / diagnostics)."""
    return list(_SPECS.values())


def read_signals(content: bytes, fmt: str, scale: str | None = None,
                 technique: str = "ftir") -> Spectrum:
    """Read raw signals via the registry, falling back to io for built-ins.

    Kept intentionally thin: the registry is the extension point; the
    built-in delegation preserves current behaviour for csv/txt/xlsx.
    """
    from .. import io as _io

    fmt = fmt.lower()
    reader = get_reader(fmt)
    if reader is not None:
        return reader(content, scale)
    # Built-in fallback (csv/txt/xlsx) — unchanged behaviour.
    if fmt in ("csv", "txt"):
        return _io.parse_csv_xlsx(content, "csv", scale=scale, technique=technique)
    if fmt == "xlsx":
        return _io.parse_csv_xlsx(content, "xlsx", scale=scale, technique=technique)
    raise ValueError(f"No reader registered for format {fmt!r}")


def _register_builtins() -> None:
    """Wire built-in formats to the existing io parsers (backwards compat)."""
    from .. import io as _io

    def _csv(content: bytes, scale: str | None) -> Spectrum:
        return _io.parse_csv_xlsx(content, "csv", scale=scale, technique="ftir")

    def _xlsx(content: bytes, scale: str | None) -> Spectrum:
        return _io.parse_csv_xlsx(content, "xlsx", scale=scale, technique="ftir")

    def _txt(content: bytes, scale: str | None) -> Spectrum:
        return _io.parse_csv_xlsx(content, "txt", scale=scale, technique="ftir")

    def _xy(content: bytes, scale: str | None) -> Spectrum:
        return _io.parse_xy(content, source="xy", technique="drx")

    def _tga(content: bytes, scale: str | None) -> Spectrum:
        return _io.parse_tga(content, source="tga", technique="tga")

    register_reader("xy", _xy, extensions=["xy"], description="XRD two-column (2θ, intensity)")
    register_reader("csv", _csv, extensions=["csv"], description="CSV two-column table")
    register_reader("txt", _txt, extensions=["txt"], description="TXT two-column table")
    register_reader("xlsx", _xlsx, extensions=["xlsx"], description="Excel two-column sheet")
    register_reader("tga", _tga, extensions=["csv", "txt"], description="TGA (Temperature, Mass%)")


_register_builtins()
