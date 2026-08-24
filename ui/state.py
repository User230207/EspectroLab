"""Session/loading helpers for the Streamlit app.

Loaders take ``technique`` explicitly (no module-level globals) so the app
stays easy to test and reason about.
"""

from __future__ import annotations

import streamlit as st

import espectrolab as el
from espectrolab.io import Spectrum


def load_uploaded(uploaded, technique: str) -> Spectrum | None:
    """Parse an uploaded CSV/TXT/XLSX/XY into a Spectrum for ``technique``."""
    try:
        ft = uploaded.name.rsplit(".", 1)[-1].lower()
        if ft == "xy":
            return el.io.parse_xy(uploaded.getvalue(), source=uploaded.name, technique=technique)
        if ft == "tga" or technique == "tga":
            return el.io.parse_tga(uploaded.getvalue(), source=uploaded.name, technique=technique)
        return el.io.parse_csv_xlsx(
            uploaded.getvalue(), ft, source=uploaded.name, technique=technique
        )
    except Exception as e:  # noqa: BLE001
        st.error(f"Erro ao ler {uploaded.name}: {e}")
        return None


def load_text(text: str, technique: str) -> Spectrum | None:
    """Parse pasted tabular text into a Spectrum for ``technique``."""
    try:
        return el.parse_text(text, source="manual", technique=technique)
    except ValueError as e:
        st.error(f"Erro: {e}")
        return None
