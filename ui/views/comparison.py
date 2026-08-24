"""Comparison view (aba Comparação)."""

from __future__ import annotations

import streamlit as st

import espectrolab as el
from espectrolab.io import Spectrum

from .. import state
from ..components import export_pdf_button, export_png_button


def render(be, nome: str, tema_escuro: bool, baseline: bool) -> None:
    """Render the comparison tab. ``baseline`` mirrors the sidebar toggle."""
    st.subheader("🆚 Comparação de Espectros")
    extras = st.file_uploader(
        "Carregar espectros adicionais", type=["csv", "txt", "xlsx"],
        accept_multiple_files=True, key="extras",
    )
    comparar: dict[str, Spectrum] = {}
    if extras:
        for uf in extras:
            sp = state.load_uploaded(uf, be.key)
            if sp:
                comparar[uf.name.rsplit(".", 1)[0]] = sp
    if comparar:
        modo = st.radio(
            "Layout", ["Sobrepostos", "Separados (empilhados)"],
            horizontal=True, key="modo_cmp")
        show_abs = st.checkbox("Absorbância na comparação", value=False)
        specs = {k: (el.correct_baseline(v) if baseline else v) for k, v in comparar.items()}
        if modo == "Sobrepostos":
            fig = el.viz.overlay_figure(specs, show_absorbance=show_abs, dark=tema_escuro)
            fig_mpl = el.viz.overlay_figure_mpl(specs, show_absorbance=show_abs, dark=False)
        else:
            fig = el.viz.comparison_figure(specs, show_absorbance=show_abs, dark=tema_escuro)
            fig_mpl = el.viz.comparison_figure_mpl(specs, show_absorbance=show_abs, dark=False)
        st.plotly_chart(fig, use_container_width=True, key="plot_aba2")

        st.subheader("💾 Exportações (Comparação)")
        c_csv, c_png, c_pdf = st.columns(3)
        with c_png:
            export_png_button(fig_mpl, f"{nome}_comparacao.png")
        with c_pdf:
            logo_cmp = st.file_uploader(
                "Logotipo (PDF comparação)", type=["png", "jpg", "jpeg"], key="logo_cmp")
            desc_cmp = st.text_input(
                "Descrição (PDF comparação)", value=f"Comparação de espectros {be.name}.",
                key="desc_cmp")
            export_pdf_button(
                spec=None, peaks=None, fig=fig_mpl,
                title=f"{nome} — Comparação", description=desc_cmp,
                file_name=f"{nome}_comparacao.pdf", logo_file=logo_cmp)
    else:
        st.info("Carregue um ou mais espectros para comparar.")
