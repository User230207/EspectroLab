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
        up = st.file_uploader("CSV, TXT, XLSX ou XY", type=["csv", "txt", "xlsx", "xy"], key="main_up")
        if up:
            spec = state.load_uploaded(up, be.key)
            if spec is not None:
                if spec.technique != be.key:
                    st.warning(
                        f"Arquivo lido como técnica '{spec.technique}', mas a aba "
                        f"é '{be.key}'. Verifique se o arquivo corresponde à técnica.")
                elif spec.metadata.get("parser_fallback"):
                    st.warning(
                        "Não foram encontradas colunas específicas (ex.: Temperatura/"
                        "Massa %). O arquivo foi lido como 2 colunas genéricas; "
                        "confira se o eixo X/Y está correto.")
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

        if be.key == "tga":
            # TGA: detect mass-loss onset events (DTG), not absorbance peaks.
            onsets = el.detect_onsets(s, prominence_min=cfg["prom"], distance_min=cfg["dist"],
                                     min_mass_loss=cfg["min_loss"])
            st.session_state["spec_proc"] = s
            st.session_state["peaks"] = onsets

            fig = el.viz.tga_figure(s, onsets=onsets, title=nome, dark=tema_escuro, backend=be)
            st.plotly_chart(fig, use_container_width=True, key="plot_aba1")
            st.subheader("🔥 Eventos Térmicos (onsets)")
            if onsets.empty:
                st.info("Nenhum evento detectado. Reduza a Proeminência Mínima.")
            else:
                st.dataframe(onsets, use_container_width=True)
                st.caption(
                    "Onsets são inferência a partir da derivada (DTG) e do critério "
                    "de proeminência; não são verdade experimental. Confirme com "
                    "especialista."
                )
        else:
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

        # DRX: heuristic phase matching (inference, not truth).
        if be.key == "drx":
            from espectrolab import analysis as _an

            mres = _an.match_phases(peaks)
            st.subheader("🔬 Matching de Fases (inferência)")
            st.caption(mres["warning"])
            rows = [
                {"Fase": m["name"], "Fórmula": m["formula"],
                 "Picos batidos": f'{m["matched"]}/{m["total"]}',
                 "Score": f'{m["score"]:.2f}'}
                for m in mres["matches"] if m["score"] > 0
            ]
            if rows:
                st.dataframe(rows, use_container_width=True)
            else:
                st.info("Nenhuma fase de referência casou com os picos detectados.")

        # Unified marker variable for exports (peaks for spectral techniques,
        # onsets for TGA). match_phases above only runs for DRX where `peaks`
        # is guaranteed to exist.
        markers = onsets if be.key == "tga" else peaks

        st.subheader("💾 Exportações")
        col_csv, col_png, col_ev = st.columns(3)
        with col_csv:
            st.download_button(
                "⬇️ Dados (CSV)",
                data=s.df.to_csv(index=False).encode("utf-8"),
                file_name=f"{nome}_dados.csv", mime="text/csv",
            )
        with col_ev:
            if markers is not None and not getattr(markers, "empty", True):
                st.download_button(
                    "⬇️ Eventos (CSV)",
                    data=markers.to_csv(index=False).encode("utf-8"),
                    file_name=f"{nome}_eventos.csv", mime="text/csv",
                )
            else:
                st.caption("Sem eventos para exportar.")
        with col_png:
            if be.key == "tga":
                mpl_fig = el.viz.tga_figure_mpl(
                    s, onsets=markers, title=nome, dark=tema_escuro, backend=be)
            else:
                mpl_fig = el.viz.signal_figure_mpl(
                    s, peaks=markers, title=nome, dark=tema_escuro, backend=be)
            export_png_button(mpl_fig, f"{nome}_espectro.png")

        st.subheader("📄 Relatório (Laudo)")
        with st.expander("📋 Dados do laudo (metadados)", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                lab_name = st.text_input("Laboratório", value="EspectroLab",
                                         key="lab_name")
                lab_address = st.text_input("Endereço do lab", value="",
                                            key="lab_address")
                sample_id = st.text_input("Identificação da amostra", value=nome,
                                          key="sample_id")
                sample_origin = st.text_input("Origem da amostra", value="",
                                              key="sample_origin")
            with c2:
                equipment = st.text_input("Equipamento", value="", key="equipment")
                operator = st.text_input("Operador", value="", key="operator")
                protocol = st.text_input("Protocolo", value="", key="protocol")
                data_hoje = __import__("datetime").date.today().isoformat()
                report_date = st.text_input("Data", value=data_hoje, key="report_date")
            if be.key == "tga":
                c3, c4 = st.columns(2)
                with c3:
                    atmosphere = st.text_input("Atmosfera (ex.: N₂, ar)",
                                               value="", key="atmosphere")
                with c4:
                    heating_rate = st.text_input("Aquecimento (ex.: 10 K/min)",
                                                 value="", key="heating_rate")
            else:
                atmosphere, heating_rate = "", ""
            observations = st.text_area("Observações", value="", height=80,
                                        key="observations")

        logo_file = st.file_uploader(
            "Logotipo (opcional, PNG/JPG)", type=["png", "jpg", "jpeg"], key="logo")
        descricao = st.text_area(
            "Descrição personalizada",
            value=f"Análise {be.name} gerada pelo EspectroLab.",
            height=100, key="desc")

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
            "processing": {
                "Proeminência mín.": f"{cfg['prom']:g}",
                "Distância mín. (pts)": f"{cfg['dist']:d}",
                "Suavização SG": "sim" if cfg["suavizar"] else "não",
                "Janela SG": f"{cfg['w_sg']:d}" if cfg["suavizar"] else "—",
                "Baseline ALS": "sim" if cfg["baseline"] else "não",
                **({"Perda mín. massa (%)": f"{cfg['min_loss']:g}"} if be.key == "tga" else {}),
            },
        }
        export_pdf_button(
            spec=s, peaks=markers, title=nome, description=descricao,
            file_name=f"{nome}_relatorio.pdf", logo_file=logo_file,
            metadata=metadata, dark=tema_escuro)

        try:
            import pathlib
            pathlib.Path("results").mkdir(exist_ok=True)
            s.df.to_csv(f"results/{nome}_processed.csv", index=False)
        except Exception:  # noqa: BLE001
            pass
