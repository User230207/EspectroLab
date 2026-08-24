"""EspectroLab interactive dashboard (Streamlit entry point).

Thin UI layer over the espectrolab package. Scientific logic lives in the
package; this file wires the technique selection, sidebar controls, and the
three analysis views. Run with::

    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from espectrolab.techniques import available_techniques, get_backend
from ui.views import comparison, individual, ratio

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
    for i, b in enumerate(opts):
        with cols[i]:
            if st.button(f"**{b.name}**\n\n_{b.note}_", key=f"sel_{b.key}", use_container_width=True):
                st.session_state["technique"] = b.key
                st.rerun()
    st.stop()

be = get_backend(technique)
st.sidebar.success(f"Modo ativo: **{be.name}**")
if st.sidebar.button("↩️ Trocar técnica", key="trocar"):
    del st.session_state["technique"]
    st.rerun()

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
    if technique == "tga":
        min_loss = st.slider(
            "Perda Mínima de Massa (%)", 0.0, 20.0, 3.0, 0.5,
            help="Só eventos com queda de massa >= este valor são listados "
                 "(elimina ruído/oscilações menores).")
    else:
        min_loss = 2.0
    st.subheader("📈 Pré-processamento")
    suavizar = st.checkbox("Suavização (Savitzky-Golay)", value=False)
    w_sg = st.slider("Janela SG", 5, 51, 11, 2) if suavizar else 11
    baseline = st.checkbox("Correção de Baseline (ALS)", value=False)
    aplicar_atr = False
    ang, n_s = 45.0, 1.5
    if technique == "ftir":
        aplicar_atr = st.checkbox("Correção ATR", value=False)
        if aplicar_atr:
            c1, c2 = st.columns(2)
            ang = c1.number_input("Ângulo (°)", 20.0, 70.0, 45.0)
            n_s = c2.number_input("n amostra", 1.0, 3.0, 1.5)

cfg = dict(aplicar_atr=aplicar_atr, ang=ang, n_s=n_s, baseline=baseline,
           suavizar=suavizar, w_sg=w_sg, prom=prom, dist=dist, min_loss=min_loss)

# ── Tabs ─────────────────────────────────────────────────────────────────
aba1, aba2, aba4 = st.tabs([
    "📊 Análise Individual", "🆚 Comparação",
    "📐 Razão entre Janelas",
])

with aba1:
    individual.render(be, nome, tema_escuro, cfg)
with aba2:
    comparison.render(be, nome, tema_escuro, baseline)
with aba4:
    ratio.render(be, technique, nome, tema_escuro)
