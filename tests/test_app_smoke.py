"""Smoke tests for the Streamlit app views (no browser needed).

Uses streamlit.testing.v1.AppTest to drive the real app and assert that
the TGA flow renders without exceptions and produces the expected
widgets/tables. These guard against regressions like the KeyError that
previously broke the comparison/ratio tabs.
"""

from __future__ import annotations

import pathlib

import pytest

try:
    from streamlit.testing.v1 import AppTest
except Exception:  # pragma: no cover
    pytest.skip("streamlit AppTest unavailable", allow_module_level=True)

_TGA_CSV = (
    "/home/retr0/Documentos/laboratório/EspectroLab/"
    "dados_ftir/falso TGA/analise_TGA_polimero_carga.csv"
)
_APP = "/home/retr0/Documentos/laboratório/Github/EspectroLab/app.py"


def _run_fresh():
    return AppTest.from_file(_APP, default_timeout=30).run()


def _select_tga(at):
    # Tela de seleção: clica no botão da técnica TGA.
    at.button(key="sel_tga").set_value(True).run()
    return at


def test_app_selects_tga_without_error():
    at = _run_fresh()
    assert not at.exception
    _select_tga(at)
    # Após selecionar TGA, a app deve renderizar sem exceção.
    assert not at.exception


def test_app_tga_upload_renders_without_keyerror():
    at = _run_fresh()
    _select_tga(at)
    data = pathlib.Path(_TGA_CSV).read_bytes()
    # Primeiro file_uploader (aba individual) — sem key explícito.
    at.file_uploader(key="main_up").set_value(
        ("analise_TGA_polimero_carga.csv", data, "text/csv")
    ).run()
    # O erro histórico era KeyError 'Wavenumber' nas abas ratio/comparison;
    # o app re-renderiza todas as abas, então qualquer exceção aparece aqui.
    assert not at.exception, f"Exceção na UI TGA: {at.exception}"


def test_app_tga_upload_produces_onset_table():
    at = _run_fresh()
    _select_tga(at)
    data = pathlib.Path(_TGA_CSV).read_bytes()
    at.file_uploader(key="main_up").set_value(
        ("analise_TGA_polimero_carga.csv", data, "text/csv")
    ).run()
    assert not at.exception
    # Deve haver ao menos um dataframe (tabela de onsets) na página.
    assert len(at.dataframe) >= 1
