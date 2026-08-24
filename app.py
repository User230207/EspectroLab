"""EspectroLab interactive dashboard (Streamlit).

Thin UI layer over the espectrolab package. All scientific logic lives in
the package; this file only handles widgets, file uploads, and wiring the
package outputs to Streamlit components. Run with::

    streamlit run app.py
"""

from __future__ import annotations

import logging

import streamlit as st

import espectrolab as el
from espectrolab.io import Spectrum
from espectrolab.techniques import available_techniques, get_backend

logging.getLogger("espectrolab").setLevel(logging.INFO)

# Read the persisted toggle BEFORE set_page_config (must be first Streamlit call).
_tema = bool(st.session_state.get("tema_escuro", False))
st.set_page_config(
    page_title="EspectroLab",
    page_icon="📊",
    layout="wide",
)

# This Streamlit build has no `theme=` arg in set_page_config; apply a dark
# UI via injected CSS so the toggle works on any version.
if _tema:
    st.markdown(
        """
        <style>
        .stApp { background-color: #0e1117; color: #fafafa; }
        .stSidebar { background-color: #161b22; }
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stSelectbox > div > div > div { background-color: #161b22; color: #fafafa; }
        .stMarkdown, .stSubheader, .stTitle, label { color: #fafafa !important; }
        .stDataFrame { background-color: #161b22; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── Tela de seleção de técnica (tipo "login") ────────────────────────────
technique = st.session_state.get("technique", None)
if technique is None:
    st.title("🧪 EspectroLab")
    st.subheader("Selecione o tipo de funcionamento")
    opts = available_techniques()
    cols = st.columns(len(opts))
    for i, be in enumerate(opts):
        with cols[i]:
            if st.button(f"**{be.name}**\n\n_{be.note}_", key=f"sel_{be.key}", use_container_width=True):
                st.session_state["technique"] = be.key
                st.rerun()
    st.stop()

be = get_backend(technique)
st.sidebar.success(f"Modo ativo: **{be.name}**")
if st.sidebar.button("↩️ Trocar técnica", key="trocar"):
    del st.session_state["technique"]
    st.rerun()


def _load_uploaded(uploaded) -> Spectrum | None:
    """Parse an uploaded CSV/TXT/XLSX into a Spectrum."""
    try:
        ft = uploaded.name.rsplit(".", 1)[-1].lower()
        return el.io.parse_csv_xlsx(
            uploaded.getvalue(), ft, source=uploaded.name, technique=technique)
    except Exception as e:  # noqa: BLE001
        st.error(f"Erro ao ler {uploaded.name}: {e}")
        return None


def _load_text(text: str) -> Spectrum | None:
    try:
        return el.parse_text(text, source="manual", technique=technique)
    except ValueError as e:
        st.error(f"Erro: {e}")
        return None


# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configurações")
    nome = st.text_input("Nome da Análise", value="Espectro")
    tema_escuro = st.checkbox(
        "🌙 Tema Escuro", value=_tema, key="tema_escuro", on_change=st.rerun,
    )
    st.subheader("🔎 Detecção de Picos")
    pmin, pmax = be.prominence_range
    prom = st.slider("Proeminência Mínima", float(pmin), float(pmax),
                     float(be.default_prominence),
                     float((pmax - pmin) / 100) or 0.001)
    dist = st.slider("Distância Mínima (pontos)", 1, 50, 10, 1)
    st.subheader("📈 Pré-processamento")
    suavizar = st.checkbox("Suavização (Savitzky-Golay)", value=False)
    w_sg = st.slider("Janela SG", 5, 51, 11, 2) if suavizar else 11
    baseline = st.checkbox("Correção de Baseline (ALS)", value=False)
    if technique == "ftir":
        aplicar_atr = st.checkbox("Correção ATR", value=False)
        if aplicar_atr:
            c1, c2 = st.columns(2)
            ang = c1.number_input("Ângulo (°)", 20.0, 70.0, 45.0)
            n_s = c2.number_input("n amostra", 1.0, 3.0, 1.5)
        else:
            ang, n_s = 45.0, 1.5
    else:
        aplicar_atr = False
        ang, n_s = 45.0, 1.5

# ── Tabs ─────────────────────────────────────────────────────────────────
aba1, aba2, aba4 = st.tabs([
    "📊 Análise Individual", "🆚 Comparação",
    "📐 Razão entre Bandas",
])

with aba1:
    col_up, col_man = st.columns(2)
    spec: Spectrum | None = None
    with col_up:
        st.subheader("📂 Carregar Arquivo")
        up = st.file_uploader("CSV, TXT ou XLSX", type=["csv", "txt", "xlsx"])
        if up:
            spec = _load_uploaded(up)
    with col_man:
        st.subheader("✏️ Entrada Manual")
        txt = st.text_area("Cole dados: numero_de_onda<sep>valor", height=160)
        if st.button("▶️ Analisar Dados Manuais") and txt.strip():
            spec = _load_text(txt)

    if spec is not None:
        # Pipeline — ATR is applied to the RAW signal first (physical
        # correction of the measurement), then baseline, then smoothing.
        s = spec
        if aplicar_atr:
            s = el.atr_correct(s, angle_deg=ang, n_sample=n_s)
        if baseline:
            s = el.correct_baseline(s)
        if suavizar:
            s = el.smooth_spectrum(s, window=w_sg)
        peaks = el.detect_peaks(s, prominence_min=prom, distance_min=dist)

        # Persist processed spectrum + peaks so other tabs (e.g. ratio
        # calculator) can reuse them without re-uploading.
        st.session_state["spec_proc"] = s
        st.session_state["peaks"] = peaks

        fig = el.viz.signal_figure(s, peaks=peaks, title=nome, dark=tema_escuro, backend=be)
        st.plotly_chart(fig, use_container_width=True, key="plot_aba1")
        st.subheader("📋 Picos Detectados")
        if peaks.empty:
            st.info("Nenhum pico detectado. Reduza a Proeminência Mínima.")
        else:
            st.dataframe(peaks, use_container_width=True)

        # Exports
        st.subheader("💾 Exportações")
        col_csv, col_png = st.columns(2)
        with col_csv:
            st.download_button(
                "⬇️ Dados (CSV)",
                data=s.df.to_csv(index=False).encode("utf-8"),
                file_name=f"{nome}_dados.csv", mime="text/csv",
            )
        with col_png:
            try:
                import io as _io
                # Figures always use a light background regardless of UI theme.
                mpl_fig = el.viz.signal_figure_mpl(
                    s, peaks=peaks, title=nome, dark=False, backend=be)
                png_bytes = _io.BytesIO()
                mpl_fig.savefig(png_bytes, format="png", dpi=150, bbox_inches="tight")
                import matplotlib.pyplot as plt
                plt.close(mpl_fig)
                st.download_button(
                    "⬇️ Figura (PNG)",
                    data=png_bytes.getvalue(), file_name=f"{nome}_espectro.png",
                    mime="image/png",
                )
            except Exception as e:  # noqa: BLE001
                st.warning(f"PNG indisponível (instale matplotlib): {e}")

        # Report customization
        st.subheader("📄 Relatório PDF")
        logo_file = st.file_uploader(
            "Logotipo (opcional, PNG/JPG)", type=["png", "jpg", "jpeg"],
            key="logo",
        )
        descricao = st.text_area(
            "Descrição personalizada",
            value=f"Análise {be.name} gerada pelo EspectroLab.",
            height=100, key="desc",
        )
        if st.button("📝 Gerar Relatório PDF"):
            try:
                import tempfile
                from pathlib import Path as _Path
                tmp = tempfile.mkdtemp()
                logo_path = None
                if logo_file is not None:
                    logo_path = _Path(tmp) / "logo.png"
                    logo_path.write_bytes(logo_file.getbuffer())
                pdf_path = _Path(tmp) / f"{nome}_relatorio.pdf"
                el.generate_pdf(
                    pdf_path, spec=s, peaks=peaks, title=nome,
                    description=descricao, logo_path=logo_path, dark=False,
                )
                st.download_button(
                    "⬇️ Baixar Relatório PDF",
                    data=pdf_path.read_bytes(), file_name=f"{nome}_relatorio.pdf",
                    mime="application/pdf",
                )
                st.success("Relatório PDF gerado.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Falha ao gerar PDF: {e}")

        # Save processed spectrum to results/ for reproducibility
        try:
            import pathlib
            pathlib.Path("results").mkdir(exist_ok=True)
            s.df.to_csv(f"results/{nome}_processed.csv", index=False)
        except Exception:  # noqa: BLE001
            pass

with aba2:
    st.subheader("🆚 Comparação de Espectros")
    extras = st.file_uploader(
        "Carregar espectros adicionais", type=["csv", "txt", "xlsx"],
        accept_multiple_files=True, key="extras",
    )
    comparar: dict[str, Spectrum] = {}
    if extras:
        for uf in extras:
            sp = _load_uploaded(uf)
            if sp:
                comparar[uf.name.rsplit(".", 1)[0]] = sp
    if comparar:
        modo = st.radio(
            "Layout", ["Sobrepostos", "Separados (empilhados)"],
            horizontal=True, key="modo_cmp",
        )
        show_abs = st.checkbox("Absorbância na comparação", value=False)
        specs = {k: (el.correct_baseline(v) if baseline else v) for k, v in comparar.items()}
        if modo == "Sobrepostos":
            fig = el.viz.overlay_figure(specs, show_absorbance=show_abs, dark=tema_escuro)
            fig_mpl = el.viz.overlay_figure_mpl(specs, show_absorbance=show_abs, dark=False)
        else:
            fig = el.viz.comparison_figure(specs, show_absorbance=show_abs, dark=tema_escuro)
            fig_mpl = el.viz.comparison_figure_mpl(specs, show_absorbance=show_abs, dark=False)
        st.plotly_chart(fig, use_container_width=True, key="plot_aba2")

        # Exports for the comparison view
        st.subheader("💾 Exportações (Comparação)")
        c_csv, c_png, c_pdf = st.columns(3)
        with c_png:
            try:
                import io as _io
                png_b = _io.BytesIO()
                fig_mpl.savefig(png_b, format="png", dpi=150, bbox_inches="tight")
                import matplotlib.pyplot as plt
                plt.close(fig_mpl)
                st.download_button(
                    "⬇️ Figura (PNG)",
                    data=png_b.getvalue(), file_name=f"{nome}_comparacao.png",
                    mime="image/png",
                )
            except Exception as e:  # noqa: BLE001
                st.warning(f"PNG indisponível: {e}")
        with c_pdf:
            logo_cmp = st.file_uploader(
                "Logotipo (PDF comparação)", type=["png", "jpg", "jpeg"], key="logo_cmp")
            desc_cmp = st.text_input(
                "Descrição (PDF comparação)", value=f"Comparação de espectros {be.name}.",
                key="desc_cmp")
            if st.button("📝 Relatório PDF", key="pdf_cmp"):
                try:
                    import tempfile
                    from pathlib import Path as _Path
                    tmp = tempfile.mkdtemp()
                    logo_path = None
                    if logo_cmp is not None:
                        logo_path = _Path(tmp) / "logo.png"
                        logo_path.write_bytes(logo_cmp.getbuffer())
                    pdf_path = _Path(tmp) / f"{nome}_comparacao.pdf"
                    el.generate_pdf(
                        pdf_path, spec=None, peaks=None, fig=fig_mpl,
                        title=f"{nome} — Comparação", description=desc_cmp,
                        logo_path=logo_path, dark=False,
                    )
                    st.download_button(
                        "⬇️ Baixar PDF", data=pdf_path.read_bytes(),
                        file_name=f"{nome}_comparacao.pdf", mime="application/pdf")
                    st.success("Relatório PDF gerado.")
                except Exception as e:  # noqa: BLE001
                    st.error(f"Falha ao gerar PDF: {e}")
    else:
        st.info("Carregue um ou mais espectros para comparar.")

with aba4:
    st.subheader("📐 Razão entre Janelas Espectrais")
    s_cmp = st.session_state.get("spec_proc")
    if s_cmp is None:
        st.info("Carregue e processe um espectro na aba Análise Individual primeiro.")
    else:
        # Generic window-ratio calculator: works for ANY technique (measures
        # peak/area in window A vs window B on the native signal).
        st.caption(f"Técnica ativa: **{be.name}**. A razão é calculada sobre "
                   f"\"{be.y_label}\" nas janelas escolhidas.")
        col_n, col_d = st.columns(2)
        with col_n:
            nlo, nhi = st.slider(
                f"Janela numerador ({be.x_label})", float(be.x_min), float(be.x_max),
                (float(be.x_min), float(be.x_max * 0.6)), 1.0, key="num_win")
        with col_d:
            dlo, dhi = st.slider(
                f"Janela denominador ({be.x_label})", float(be.x_min), float(be.x_max),
                (float(be.x_max * 0.6), float(be.x_max)), 1.0, key="den_win")
        metric = st.radio("Métrica", ["peak", "area"], index=0, horizontal=True, key="metric")
        custom = {"id": "custom", "num": [nlo, nhi], "den": [dlo, dhi], "metric": metric}
        if st.button("▶️ Calcular Razão", key="calc_ratio"):
            val = el.compute_named_ratio(s_cmp, custom, method=metric)
            st.success(f"**Razão (A/B) = {val:.4f}**")
        # FTIR-only named shortcuts (chemically meaningful ratios)
        if technique == "ftir":
            st.divider()
            ratios = el.load_band_ratios()
            opt = st.selectbox(
                "Razão pré-definida (FTIR)",
                options=list(ratios.keys()),
                format_func=lambda k: ratios[k]["name"],
                key="ratio_sel",
            )
            rdef = ratios[opt]
            st.caption(rdef.get("description", ""))
            metric2 = st.radio("Métrica (predef.)", ["peak", "area"], index=0,
                               horizontal=True, key="metric2")
            if st.button("▶️ Calcular Razão Predefinida", key="calc_ratio2"):
                val = el.compute_named_ratio(s_cmp, rdef, method=metric2)
                st.success(f"**{rdef['name']} = {val:.4f}**")
        # Plot with shaded windows
        fig_r = el.viz.signal_figure(s_cmp, peaks=st.session_state.get("peaks"),
                                     title=nome, dark=tema_escuro, backend=be)
        fig_r.add_vrect(x0=nlo, x1=nhi, fillcolor="rgba(31,119,195,0.15)",
                        line_width=0, annotation_text="num", annotation_position="top left")
        fig_r.add_vrect(x0=dlo, x1=dhi, fillcolor="rgba(255,127,14,0.15)",
                        line_width=0, annotation_text="den", annotation_position="top right")
        st.plotly_chart(fig_r, use_container_width=True, key="plot_aba4_ratio")
