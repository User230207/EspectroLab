"""Individual analysis view (aba Análise Individual)."""

from __future__ import annotations

import streamlit as st

import espectrolab as el
from espectrolab.io import Spectrum

from .. import state
from ..components import export_pdf_button, export_png_button


def render(be, nome: str, tema_escuro: bool, cfg: dict) -> None:
    """Render the individual-analysis tab.

    ``cfg`` carries the sidebar control values: aplicar_atr, ang, n_s,
    baseline, suavizar, w_sg, prom, dist.
    """
    col_up, col_man = st.columns(2)
    spec: Spectrum | None = None
    with col_up:
        st.subheader("📂 Carregar Arquivo")
        up = st.file_uploader("CSV, TXT ou XLSX", type=["csv", "txt", "xlsx"])
        if up:
            spec = state.load_uploaded(up, be.key)
    with col_man:
        st.subheader("✏️ Entrada Manual")
        txt = st.text_area("Cole dados: numero_de_onda<sep>valor", height=160)
        if st.button("▶️ Analisar Dados Manuais") and txt.strip():
            spec = state.load_text(txt, be.key)

    if spec is not None:
        s = spec
        if cfg["aplicar_atr"]:
            s = el.atr_correct(s, angle_deg=cfg["ang"], n_sample=cfg["n_s"])
        if cfg["baseline"]:
            s = el.correct_baseline(s)
        if cfg["suavizar"]:
            s = el.smooth_spectrum(s, window=cfg["w_sg"])
        peaks = el.detect_peaks(s, prominence_min=cfg["prom"], distance_min=cfg["dist"])

        st.session_state["spec_proc"] = s
        st.session_state["peaks"] = peaks

        fig = el.viz.signal_figure(s, peaks=peaks, title=nome, dark=tema_escuro, backend=be)
        st.plotly_chart(fig, use_container_width=True, key="plot_aba1")
        st.subheader("📋 Picos Detectados")
        if peaks.empty:
            st.info("Nenhum pico detectado. Reduza a Proeminência Mínima.")
        else:
            st.dataframe(peaks, use_container_width=True)

        st.subheader("💾 Exportações")
        col_csv, col_png = st.columns(2)
        with col_csv:
            st.download_button(
                "⬇️ Dados (CSV)",
                data=s.df.to_csv(index=False).encode("utf-8"),
                file_name=f"{nome}_dados.csv", mime="text/csv",
            )
        with col_png:
            mpl_fig = el.viz.signal_figure_mpl(
                s, peaks=peaks, title=nome, dark=False, backend=be)
            export_png_button(mpl_fig, f"{nome}_espectro.png")

        st.subheader("📄 Relatório PDF")
        logo_file = st.file_uploader(
            "Logotipo (opcional, PNG/JPG)", type=["png", "jpg", "jpeg"], key="logo")
        descricao = st.text_area(
            "Descrição personalizada",
            value=f"Análise {be.name} gerada pelo EspectroLab.",
            height=100, key="desc")
        export_pdf_button(
            spec=s, peaks=peaks, title=nome, description=descricao,
            file_name=f"{nome}_relatorio.pdf", logo_file=logo_file)

        try:
            import pathlib
            pathlib.Path("results").mkdir(exist_ok=True)
            s.df.to_csv(f"results/{nome}_processed.csv", index=False)
        except Exception:  # noqa: BLE001
            pass
