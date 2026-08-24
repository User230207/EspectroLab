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
                if sp.technique != be.key:
                    st.warning(
                        f"{uf.name}: lido como '{sp.technique}', mas a aba é "
                        f"'{be.key}'. Confira a técnica.")
                elif sp.metadata.get("parser_fallback"):
                    st.warning(
                        f"{uf.name}: colunas específicas não encontradas; lido como "
                        f"2 colunas genéricas. Confira o eixo X/Y.")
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
        with st.expander("📋 Dados do laudo (metadados)", expanded=False):
            cc1, cc2 = st.columns(2)
            with cc1:
                lab_name = st.text_input("Laboratório", value="EspectroLab",
                                         key="cmp_lab_name")
                lab_address = st.text_input("Endereço do lab", value="",
                                            key="cmp_lab_address")
                sample_id = st.text_input("Identificação", value=nome,
                                          key="cmp_sample_id")
                sample_origin = st.text_input("Origem", value="",
                                              key="cmp_sample_origin")
            with cc2:
                equipment = st.text_input("Equipamento", value="",
                                          key="cmp_equipment")
                operator = st.text_input("Operador", value="", key="cmp_operator")
                protocol = st.text_input("Protocolo", value="", key="cmp_protocol")
                data_hoje = __import__("datetime").date.today().isoformat()
                report_date = st.text_input("Data", value=data_hoje,
                                            key="cmp_report_date")
            if be.key == "tga":
                ct3, ct4 = st.columns(2)
                with ct3:
                    atmosphere = st.text_input("Atmosfera (ex.: N₂, ar)",
                                               value="", key="cmp_atmosphere")
                with ct4:
                    heating_rate = st.text_input("Aquecimento (ex.: 10 K/min)",
                                                 value="", key="cmp_heating_rate")
            else:
                atmosphere, heating_rate = "", ""
            observations = st.text_area("Observações", value="", height=80,
                                        key="cmp_observations")

        c_csv, c_png, c_pdf = st.columns(3)
        with c_png:
            export_png_button(fig_mpl, f"{nome}_comparacao.png")
        with c_pdf:
            logo_cmp = st.file_uploader(
                "Logotipo (PDF comparação)", type=["png", "jpg", "jpeg"],
                key="logo_cmp")
            desc_cmp = st.text_input(
                "Descrição (PDF comparação)", value=f"Comparação de espectros {be.name}.",
                key="desc_cmp")
            metadata = {
                "lab_name": lab_name,
                "lab_address": lab_address,
                "sample_id": sample_id,
                "sample_origin": sample_origin,
                "equipment": equipment,
                "operator": operator,
                "protocol": protocol,
                "date": report_date,
                "atmosphere": atmosphere,
                "heating_rate": heating_rate,
                "observations": observations,
                "technique": be.key,
                "samples": list(comparar.keys()),
            }
            export_pdf_button(
                spec=None, peaks=None, fig=fig_mpl,
                title=f"{nome} — Comparação", description=desc_cmp,
                file_name=f"{nome}_comparacao.pdf", logo_file=logo_cmp,
                metadata=metadata)
    else:
        st.info("Carregue um ou mais espectros para comparar.")
