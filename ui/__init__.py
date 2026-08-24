"""EspectroLab Streamlit application package.

Thin UI layer over the espectrolab package. All scientific logic lives in
the package; these modules only handle widgets, file uploads, and wiring
package outputs to Streamlit components. Entry point: ``app.py``.
"""

from __future__ import annotations

import logging

import streamlit as st

import espectrolab as el
from espectrolab.io import Spectrum
from espectrolab.techniques import available_techniques, get_backend

logging.getLogger("espectrolab").setLevel(logging.INFO)

__all__ = ["el", "st", "Spectrum", "available_techniques", "get_backend"]
