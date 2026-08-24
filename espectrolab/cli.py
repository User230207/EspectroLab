"""Minimal command-line entry point (``espectrolab`` after install).

Demonstrates the core pipeline on a CSV and exits without launching the
interactive app. The Streamlit dashboard lives in ``app.py``.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .analysis import detect_peaks
from .io import read_spectrum


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="espectrolab",
        description="Reproducible FTIR spectroscopy toolkit (core CLI).",
    )
    parser.add_argument("--version", action="version", version=f"espectrolab {__version__}")
    parser.add_argument("spectrum", nargs="?", help="Path to a CSV/TXT/XLSX spectrum.")
    parser.add_argument("--scale", choices=["percent", "fraction", "absorbance"],
                        default=None, help="Override intensity scale detection.")
    args = parser.parse_args(argv)

    if not args.spectrum:
        parser.print_help()
        return 0

    spec = read_spectrum(args.spectrum, scale=args.scale)
    peaks = detect_peaks(spec)
    print(f"Loaded {len(spec.wavenumber)} points, "
          f"{spec.wn_min:.0f}-{spec.wn_max:.0f} cm⁻¹, scale={spec.scale}")
    print(f"Detected {len(peaks)} peaks.")
    if not peaks.empty:
        top = peaks.head(5)
        for _, r in top.iterrows():
            print(f"  {r['Wavenumber']:7.1f} cm⁻¹  A={r['Absorbancia']:.4f}  "
                  f"{r['Ligacao']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
