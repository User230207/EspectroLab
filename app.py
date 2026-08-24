"""EspectroLab interactive dashboard (Streamlit).

Thin UI layer over the espectrolab package. All scientific logic lives in
the package; this file only handles widgets, file uploads, and wiring the
package outputs to Streamlit components. Run with::

    streamlit run app.py
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

import espectrolab as el
from espectrolab.io import Spectrum

logging.getLogger("espectrolab").setLevel(logging.INFO)

# Read the persisted toggle BEFORE set_page_config (must be first Streamlit call).
_tema = bool(st.session_state.get("tema_escuro", False))
st.set_page_config(
    page_title="EspectroLab — FTIR",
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


def _load_uploaded(uploaded) -> Spectrum | None:
    """Parse an uploaded CSV/TXT/XLSX into a Spectrum."""
    try:
        ft = uploaded.name.rsplit(".", 1)[-1].lower()
        return el.io.parse_csv_xlsx(uploaded.getvalue(), ft, source=uploaded.name)
    except Exception as e:  # noqa: BLE001
        st.error(f"Erro ao ler {uploaded.name}: {e}")
        return None


def _load_text(text: str) -> Spectrum | None:
    try:
        return el.parse_text(text, source="manual")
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
    prom = st.slider("Proeminência Mínima", 0.001, 0.5, 0.02, 0.001)
    dist = st.slider("Distância Mínima (pontos)", 1, 50, 10, 1)
    st.subheader("📈 Pré-processamento")
    suavizar = st.checkbox("Suavização (Savitzky-Golay)", value=False)
    w_sg = st.slider("Janela SG", 5, 51, 11, 2) if suavizar else 11
    baseline = st.checkbox("Correção de Baseline (ALS)", value=False)
    aplicar_atr = st.checkbox("Correção ATR", value=False)
    if aplicar_atr:
        c1, c2 = st.columns(2)
        ang = c1.number_input("Ângulo (°)", 20.0, 70.0, 45.0)
        n_s = c2.number_input("n amostra", 1.0, 3.0, 1.5)
    else:
        ang, n_s = 45.0, 1.5

# ── Tabs ─────────────────────────────────────────────────────────────────
aba1, aba2, aba3, aba4 = st.tabs([
    "📊 Análise Individual", "🆚 Comparação",
    "🔍 Identificação", "📐 Razão entre Bandas",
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

        fig = el.viz.spectrum_figure(s, peaks=peaks, title=nome, dark=tema_escuro)
        st.plotly_chart(fig, use_container_width=True)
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
                mpl_fig = el.viz.spectrum_figure_mpl(
                    s, peaks=peaks, title=nome, dark=False)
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
            value="Análise FTIR gerada pelo EspectroLab.",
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
        show_abs = st.checkbox("Absorbância na comparação", value=False)
        specs = {k: (el.correct_baseline(v) if baseline else v) for k, v in comparar.items()}
        st.plotly_chart(
            el.viz.comparison_figure(specs, show_absorbance=show_abs, dark=tema_escuro),
            use_container_width=True,
        )

with aba3:
    st.subheader("🔍 Identificação Automática de Compostos")
    if spec is not None:
        pk = el.detect_peaks(spec, prominence_min=prom, distance_min=dist)
        if pk.empty:
            st.warning("Nenhum pico detectado.")
        else:
            res = el.identify_sample(pk)
            st.markdown(f"### 🏆 {res['best']} ({res['score']*100:.0f}%)")
            st.info(res["description"])
            scores_df = pd.DataFrame([
                {"Composto": k, "Similaridade (%)": round(v * 100, 1)}
                for k, v in res["scores"].items()
            ]).sort_values("Similaridade (%)", ascending=False)
            st.dataframe(scores_df, use_container_width=True)
    else:
        st.info("Carregue um espectro na aba Análise Individual primeiro.")

with aba4:
    st.subheader("📐 Razão entre Bandas Espectrais")
    st.info(
        "Use el.band_ratio(spec, (lo,hi), (lo,hi)) — ex.: "
        "A1720/A1530 = el.band_ratio(s, (1700,1750), (1500,1560))."
    )
