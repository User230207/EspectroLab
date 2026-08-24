import re
import json
from datetime import datetime
from pathlib import Path
import io
import hashlib
import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import find_peaks, savgol_filter
from scipy.sparse import diags, csc_matrix
from scipy.sparse.linalg import spsolve
import plotly.io as pio
import streamlit as st

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

HAS_KALEIDO = False #kaleido desativado (incompatível com Python 3.14)

# ── Silencia logs desnecessários ─────────────────────────────────────
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
logging.getLogger("watchdog.observers.inotify_buffer").setLevel(logging.WARNING)

# ==============================
# PDF (reportlab)
# ==============================
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph,
                                    Spacer, Image, Table, TableStyle,
                                    HRFlowable)
    from reportlab.lib.units import inch, cm
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    HAS_REPORTLAB = True
except Exception:
    HAS_REPORTLAB = False

# ==============================
# CONFIGURAÇÕES GERAIS
# ==============================
st.set_page_config(
    page_title="Sistema de Análise FTIR",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_DIR = Path("analises_ftir")
DATA_DIR.mkdir(exist_ok=True)

WN_MIN = 500
WN_MAX = 4000

# ==============================
# PALETA DE CORES
# ==============================
CORES_AMOSTRAS = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#17becf",
]

# ==============================
# AMOSTRAS DE REFERÊNCIA
# ==============================
REFERENCE_SPECTRA = {
    "PU Puro": {
        "bandas": [3300, 2920, 2850, 1720, 1600, 1530, 1220, 1080],
        "descricao": "Poliuretano puro: N–H, C–H, C=O (uretano), N–H (amida II), C–O–C.",
        "cor": "#e74c3c"
    },
    "Zeólita Clinoptilolita": {
        "bandas": [3450, 1640, 1050, 790, 600, 470],
        "descricao": "Clinoptilolita: Si–O–Si (~1050), Al–O (~790), O–H água (~3450).",
        "cor": "#2980b9"
    },
    "Complexo Cu(I)-Piridina": {
        "bandas": [3050, 1600, 1480, 1440, 760, 700, 450],
        "descricao": "Cu(I)-Py: piridina coordenada (~1600, ~1480) e Cu–N (~450).",
        "cor": "#27ae60"
    },
    "Complexo Cu(I)-TMP": {
        "bandas": [2980, 1300, 1160, 920, 750, 550],
        "descricao": "Cu(I)-Trimetilfosfina: P–C (~750), Cu–P (~550), P–O (~1160).",
        "cor": "#8e44ad"
    },
    "PU + Zeólita": {
        "bandas": [3350, 2920, 1720, 1530, 1050, 790, 470],
        "descricao": "PU+Zeólita: combinação PU e clinoptilolita.",
        "cor": "#e67e22"
    },
    "PU + Complexo de Cobre": {
        "bandas": [3300, 2920, 1720, 1600, 1530, 1480, 450],
        "descricao": "PU+Cu: bandas de PU modificadas pela coordenação com Cu(I).",
        "cor": "#16a085"
    },
}

# ==============================
# BANDAS FTIR
# ==============================
BAND_ASSIGNMENTS = {
    (3700, 3200): "N–H / O–H (uretano/ureia/hidroxila)",
    (3000, 2800): "C–H (alifático CH₂ / CH₃)",
    (2280, 2250): "NCO livre (isocianato)",
    (1750, 1700): "C=O (éster / uretdiona / PU)",
    (1680, 1600): "C=C / C=O conjugado (aromático / ureia)",
    (1550, 1500): "N–H (dobramento, amida II / ureia)",
    (1480, 1400): "C–H (dobramento CH₂/CH₃)",
    (1300, 1200): "C–O–C (éter / poliol)",
    (1150, 1000): "C–O (éter / álcool / poliol)",
    (900,   700): "C–H (aromático, fora do plano)",
    (1100, 1000): "Si–O–Si (silicatos / zeólita)",
    (900,   800): "Al–O (aluminossilicatos / zeólita)",
    (650,   600): "Cu–O (óxidos de cobre)",
    (550,   500): "Cu–P / Cu–I (ligante fosfina/cobre)",
    (1050,  950): "P–O (fosfatos / trimetilfosfina)",
    (480,   430): "Cu–N / Cu–Py (ligante piridina de cobre)",
    (800,   700): "C–O (carbonatos, CO₃²⁻)",
    (550,   450): "Fe–O (óxidos de ferro)",
    (3500, 3000): "O–H (água adsorvida / minerais)",
    (1650, 1600): "H–O–H (água de hidratação)",
    (1450, 1400): "C–O (carbonatos, CO₃²⁻)",
    (2380, 2300): "CO₂ (atmosférico)",
}

# ==============================
# FUNÇÕES AUXILIARES
# ==============================
def get_assignment(wn: float) -> str:
    matches = []
    for (high, low), label in BAND_ASSIGNMENTS.items():
        lo = min(low, high)
        hi = max(low, high)
        if lo <= wn <= hi:
            matches.append((hi - lo, label))
    if not matches:
        return "Fingerprint / outros"
    matches.sort(key=lambda x: x[0])
    return matches[0][1]


def baseline_als(y: np.ndarray, lam: float = 1e5,
                 p: float = 0.01, niter: int = 10) -> np.ndarray:
    L = len(y)
    D_arr = np.diff(np.eye(L), 2)
    D_sp  = csc_matrix(lam * D_arr.T.dot(D_arr))
    w = np.ones(L)
    z = y.copy()
    for _ in range(niter):
        W = csc_matrix(np.diag(w))
        Z = W + D_sp
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def suavizar_espectro(y: np.ndarray, window: int = 11,
                      polyorder: int = 3) -> np.ndarray:
    window = window if window % 2 == 1 else window + 1
    window = max(window, polyorder + 2)
    if len(y) < window:
        return y
    return savgol_filter(y, window_length=window, polyorder=polyorder)


def _normalizar_df(df: pd.DataFrame) -> pd.DataFrame:
    val_max = df["Trans_raw"].max()
    val_min = df["Trans_raw"].min()
    logger.debug("Brutos: min=%.6f | max=%.6f", val_min, val_max)

    if val_max > 2.0:
        df["Transmitancia"] = df["Trans_raw"] / 100.0
    elif val_min >= 0.0 and (df["Trans_raw"] > 0.5).mean() > 0.5:
        df["Transmitancia"] = df["Trans_raw"]
    else:
        df["Transmitancia"] = 10 ** (-df["Trans_raw"].clip(lower=0))

    df["Absorbancia"] = -np.log10(df["Transmitancia"].clip(lower=1e-6))
    df = df[(df["Wavenumber"] >= WN_MIN) & (df["Wavenumber"] <= WN_MAX)]
    df = df.sort_values("Wavenumber", ascending=False).reset_index(drop=True)
    logger.debug("DF final: %d pontos | WN: %.1f–%.1f",
                 len(df), df["Wavenumber"].min(), df["Wavenumber"].max())
    return df


def calcular_razao_bandas(df: pd.DataFrame,
                           banda_num: tuple,
                           banda_den: tuple) -> float:
    def abs_max(b):
        mask = (df["Wavenumber"] >= min(b)) & (df["Wavenumber"] <= max(b))
        sub  = df.loc[mask, "Absorbancia"]
        return sub.max() if not sub.empty else np.nan

    n = abs_max(banda_num)
    d = abs_max(banda_den)
    if np.isnan(n) or np.isnan(d) or d == 0:
        return np.nan
    return n / d


def identificar_amostra(picos: pd.DataFrame) -> dict:
    """
    Compara picos detectados com bandas de referência
    e retorna o composto mais provável com score de similaridade.
    """
    if picos is None or picos.empty:
        return {}

    wns = set(picos["Wavenumber"].values)
    scores = {}

    for nome, info in REFERENCE_SPECTRA.items():
        hits = 0
        for banda_ref in info["bandas"]:
            for wn in wns:
                if abs(wn - banda_ref) <= 30:
                    hits += 1
                    break
        scores[nome] = hits / max(len(info["bandas"]), 1)

    melhor      = max(scores, key=scores.get)
    melhor_score = scores[melhor]

    return {
        "melhor":  melhor,
        "score":   melhor_score,
        "scores":  scores,
        "descricao": REFERENCE_SPECTRA[melhor]["descricao"]
    }


# ==============================
# PARSERS
# ==============================
@st.cache_data
def parse_spectrum_from_text(text: str) -> pd.DataFrame:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"[\s,;]+", line)
        if len(parts) < 2:
            continue
        try:
            wn  = float(parts[0].replace(",", "."))
            val = float(parts[1].replace(",", "."))
            rows.append((wn, val))
        except ValueError:
            continue
    if not rows:
        raise ValueError("Nenhum par numérico válido encontrado.")
    df = pd.DataFrame(rows, columns=["Wavenumber", "Trans_raw"])
    return _normalizar_df(df)


def parse_spectrum_from_csv_xlsx(file_content: io.BytesIO,
                                  file_type: str) -> pd.DataFrame:
    file_content.seek(0)
    df = None

    if file_type in ["csv", "txt"]:
        raw_text = None
        for encoding in ["utf-8", "latin-1", "cp1252", "iso-8859-1"]:
            try:
                file_content.seek(0)
                raw_text = file_content.read().decode(encoding)
                logger.debug("Encoding: '%s'", encoding)
                break
            except Exception:
                continue

        if raw_text is None:
            raise ValueError("Não foi possível decodificar o arquivo.")

        logger.debug("Primeiras linhas:\n%s",
                     "\n".join(raw_text.splitlines()[:5]))

        linhas_validas = [
            l.strip() for l in raw_text.splitlines()
            if l.strip() and re.match(r'^[-+]?\d', l.strip())
        ]

        if not linhas_validas:
            raise ValueError("Nenhuma linha numérica encontrada.")

        logger.debug("%d linhas numéricas.", len(linhas_validas))

        amostra = linhas_validas[:10]
        virgulas_por_linha = sum(l.count(',') for l in amostra) / max(len(amostra), 1)
        pontos_por_linha   = sum(l.count('.') for l in amostra) / max(len(amostra), 1)

        logger.debug("vírgulas/linha=%.2f | pontos/linha=%.2f",
                     virgulas_por_linha, pontos_por_linha)

        if virgulas_por_linha <= 1.5:
            separador_prioritario = ','
            texto_para_parse = "\n".join(linhas_validas)
        else:
            linhas_conv = [re.sub(r'(\d),(\d)', r'\1.\2', l)
                           for l in linhas_validas]
            texto_para_parse = "\n".join(linhas_conv)
            if any(';' in l for l in amostra):
                separador_prioritario = ';'
            elif any('\t' in l for l in amostra):
                separador_prioritario = '\t'
            else:
                separador_prioritario = r'\s+'

        separadores = [separador_prioritario] + [
            s for s in [',', '\t', ';', r'\s+']
            if s != separador_prioritario
        ]

        for sep in separadores:
            try:
                temp_io = io.StringIO(texto_para_parse)
                temp_df = pd.read_csv(
                    temp_io, sep=sep, header=None,
                    on_bad_lines='skip', engine='python', decimal='.'
                )
                temp_df = temp_df.apply(pd.to_numeric, errors='coerce')
                temp_df = temp_df.dropna(axis=1, how='all').dropna(how='all')
                logger.debug("Sep '%s': shape=%s", sep, temp_df.shape)

                if temp_df.shape[1] >= 2 and len(temp_df) >= 5:
                    df = temp_df.iloc[:, :2].copy()
                    df.columns = ['Wavenumber', 'Trans_raw']
                    logger.debug("OK: sep='%s' | %d pontos", sep, len(df))
                    break
            except Exception as e:
                logger.debug("Sep '%s' falhou: %s", sep, e)
                continue

    elif file_type == "xlsx":
        try:
            file_content.seek(0)
            temp_df = pd.read_excel(file_content, header=None,
                                    engine='openpyxl')
            numeric_cols = [
                c for c in temp_df.columns
                if pd.to_numeric(temp_df[c], errors='coerce').notna().sum() >= 5
            ]
            if len(numeric_cols) >= 2:
                df = temp_df[numeric_cols[:2]].copy()
                df.columns = ['Wavenumber', 'Trans_raw']
                df = df.apply(pd.to_numeric, errors='coerce').dropna()
            else:
                raise ValueError("Menos de 2 colunas numéricas no XLSX.")
        except Exception as e:
            raise ValueError(f"Erro ao ler XLSX: {e}")

    if df is None or df.empty:
        raise ValueError("Não foi possível extrair dados válidos do arquivo.")

    return _normalizar_df(df)


# ==============================
# DETECÇÃO DE PICOS
# ==============================
def detectar_picos(df: pd.DataFrame,
                   proeminencia_min: float = 0.02,
                   distancia_min: int = 10) -> pd.DataFrame:
    y   = df["Absorbancia"].values
    wns = df["Wavenumber"].values

    idx, props = find_peaks(
        y,
        prominence=proeminencia_min,
        distance=distancia_min
    )

    if len(idx) == 0:
        return pd.DataFrame(columns=[
            "Wavenumber", "Absorbancia", "Transmitancia",
            "Ligacao", "Prominence"
        ])

    picos = pd.DataFrame({
        "Wavenumber":   wns[idx],
        "Absorbancia":  y[idx],
        "Transmitancia": df["Transmitancia"].values[idx],
        "Prominence":   props["prominences"],
    })
    picos["Ligacao"] = picos["Wavenumber"].apply(get_assignment)
    return picos.sort_values("Wavenumber", ascending=False).reset_index(drop=True)


# ==============================
# FIGURA FTIR PRINCIPAL
# ==============================
def figura_ftir(df: pd.DataFrame,
                picos: pd.DataFrame,
                titulo: str,
                show_absorbance: bool = True,
                suavizar: bool = False,
                window_sg: int = 11,
                aplicar_baseline: bool = False,
                comparar_refs: list = None,
                tema_escuro: bool = False) -> go.Figure:

    col_y  = "Absorbancia" if show_absorbance else "Transmitancia"
    label_y = "Absorbância (u.a.)" if show_absorbance else "Transmitância"

    y = df[col_y].values.copy()

    if suavizar:
        y = suavizar_espectro(y, window=window_sg)

    if aplicar_baseline and show_absorbance:
        try:
            bl = baseline_als(y)
            y  = y - bl
        except Exception as e:
            logger.warning("Baseline falhou: %s", e)

    template = "plotly_dark" if tema_escuro else "plotly_white"
    cor_linha = "#00bfff" if tema_escuro else "#1f77b4"

    fig = go.Figure()

    # Espectro principal
    fig.add_trace(go.Scatter(
        x=df["Wavenumber"].values,
        y=y,
        mode="lines",
        name=titulo,
        line=dict(color=cor_linha, width=1.5)
    ))

    # Marcadores de picos
    if picos is not None and not picos.empty:
        y_picos = picos[col_y].values
        if suavizar:
            y_picos_interp = np.interp(
                picos["Wavenumber"].values,
                df["Wavenumber"].values[::-1],
                y[::-1]
            )
            y_picos = y_picos_interp

        fig.add_trace(go.Scatter(
            x=picos["Wavenumber"].values,
            y=y_picos,
            mode="markers+text",
            name="Picos",
            marker=dict(color="red", size=7, symbol="triangle-down"),
            text=[f"{wn:.0f}" for wn in picos["Wavenumber"].values],
            textposition="top center",
            textfont=dict(size=9),
        ))

    # Linhas de referência verticais
    if comparar_refs:
        for nome_ref in comparar_refs:
            if nome_ref in REFERENCE_SPECTRA:
                info = REFERENCE_SPECTRA[nome_ref]
                for banda in info["bandas"]:
                    if WN_MIN <= banda <= WN_MAX:
                        fig.add_vline(
                            x=banda,
                            line=dict(color=info["cor"],
                                      width=1, dash="dot"),
                            annotation_text=f"{nome_ref[:6]}·{banda}",
                            annotation_font_size=8,
                            annotation_position="top"
                        )

    fig.update_layout(
        title=dict(text=f"Espectro FTIR — {titulo}", font=dict(size=16)),
        xaxis=dict(
            title="Número de Onda (cm⁻¹)",
            range=[WN_MAX, WN_MIN],   # 4000 → 500 (padrão FTIR)
            tickmode="linear",
            dtick=500,
            showgrid=True,
            gridcolor="rgba(128,128,128,0.2)"
        ),
        yaxis=dict(
            title=label_y,
            showgrid=True,
            gridcolor="rgba(128,128,128,0.2)"
        ),
        template=template,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=520,
        margin=dict(l=60, r=30, t=80, b=60)
    )

    return fig


# ==============================
# FIGURA COMPARATIVA
# ==============================
def figura_comparativa(espectros: dict,
                        show_absorbance: bool = False,
                        tema_escuro: bool = False) -> go.Figure:
    col_y   = "Absorbancia" if show_absorbance else "Transmitancia"
    label_y = "Absorbância (u.a.)" if show_absorbance else "Transmitância"
    template = "plotly_dark" if tema_escuro else "plotly_white"

    nomes = list(espectros.keys())
    n     = len(nomes)

    # Altura dinâmica: 200px por espectro, mínimo 400px
    altura_total = max(400, n * 200)

    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,        # zoom/pan sincronizado em todos
        vertical_spacing=0.06,
        subplot_titles=nomes
    )

    for i, nome in enumerate(nomes):
        df_e = espectros[nome]
        cor  = CORES_AMOSTRAS[i % len(CORES_AMOSTRAS)]
        row  = i + 1

        fig.add_trace(
            go.Scatter(
                x=df_e["Wavenumber"].values,
                y=df_e[col_y].values,
                mode="lines",
                name=nome,
                line=dict(color=cor, width=1.5),
                showlegend=True,
            ),
            row=row, col=1
        )

        # Eixo Y individual por subplot
        fig.update_yaxes(
            title_text=label_y,
            title_font=dict(size=10),
            showgrid=True,
            gridcolor="rgba(128,128,128,0.2)",
            row=row, col=1
        )

    # Eixo X somente no último subplot (compartilhado com os demais)
    fig.update_xaxes(
        title_text="Número de Onda (cm⁻¹)",
        range=[WN_MAX, WN_MIN],   # 4000 → 500 (padrão FTIR)
        tickmode="linear",
        dtick=500,
        showgrid=True,
        gridcolor="rgba(128,128,128,0.2)",
        row=n, col=1
    )

    fig.update_layout(
        title=dict(
            text="Comparação de Espectros FTIR",
            font=dict(size=16)
        ),
        height=altura_total,
        template=template,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=70, r=30, t=80, b=60)
    )

    return fig

# ==============================
# EXPORTAR PNG
# ==============================

# ── Verificação de backend matplotlib ────────────────────────────
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

def grafico_para_png(fig: go.Figure, show_abs: bool,
                     width: int = 1400, height: int = 600) -> bytes | None:
    """
    Exporta figura como PNG usando matplotlib.
    - Se a figura tiver múltiplos traces (comparação),
      renderiza cada um em subplot empilhado verticalmente.
    - Se for análise individual, renderiza normalmente.
    """
    if not HAS_MATPLOTLIB:
        logger.error("matplotlib não disponível.")
        return None

    try:
        col_y   = "Absorbancia" if show_abs else "Transmitancia"
        label_y = "Absorbância (u.a.)" if show_abs else "Transmitância"

        traces = [t for t in fig.data if hasattr(t, "x") and t.x is not None]
        n      = len(traces)

        if n == 0:
            logger.warning("Nenhum trace encontrado na figura.")
            return None

        dpi = 150

        # ── MÚLTIPLOS TRACES → subplots empilhados ───────────────
        if n > 1:
            altura_fig = max(4, n * 2.2)   # 2.2 polegadas por subplot
            fig_mpl, axes = plt.subplots(
                nrows=n, ncols=1,
                figsize=(width / dpi, altura_fig),
                dpi=dpi,
                sharex=True               # eixo X compartilhado
            )

            # Garante que axes seja sempre iterável
            if n == 1:
                axes = [axes]

            for ax, trace in zip(axes, traces):
                cor = (trace.line.color
                       if hasattr(trace, "line") and trace.line.color
                       else "#1f77b4")
                nome = trace.name or ""

                ax.plot(
                    trace.x, trace.y,
                    color=cor, linewidth=1.2
                )
                ax.set_ylabel(label_y, fontsize=8)
                ax.set_title(nome, fontsize=9, pad=3)
                ax.set_xlim(WN_MAX, WN_MIN)   # 4000 → 500
                ax.grid(True, alpha=0.3)
                ax.tick_params(labelsize=8)

            # Eixo X apenas no último subplot
            axes[-1].set_xlabel("Número de Onda (cm⁻¹)", fontsize=10)

            fig_mpl.suptitle(
                "Comparação de Espectros FTIR",
                fontsize=13, y=1.01
            )
            plt.tight_layout()

        # ── TRACE ÚNICO → espectro individual ────────────────────
        else:
            df_plot  = st.session_state.get("df_atual")
            picos_pl = st.session_state.get("picos_atuais")
            nome_pl  = st.session_state.get("nome_analise", "Espectro")

            fig_mpl, ax = plt.subplots(
                figsize=(width / dpi, height / dpi),
                dpi=dpi
            )

            # Usa dados do session_state se disponíveis
            if df_plot is not None:
                ax.plot(
                    df_plot["Wavenumber"].values,
                    df_plot[col_y].values,
                    color="#1f77b4", linewidth=1.2,
                    label=nome_pl
                )

                # Picos detectados
                if picos_pl is not None and not picos_pl.empty:
                    ax.scatter(
                        picos_pl["Wavenumber"].values,
                        picos_pl[col_y].values,
                        color="red", s=40,
                        marker="v", zorder=5, label="Picos"
                    )
                    for _, row in picos_pl.iterrows():
                        ax.annotate(
                            f"{row['Wavenumber']:.0f}",
                            xy=(row["Wavenumber"], row[col_y]),
                            xytext=(0, 10),
                            textcoords="offset points",
                            fontsize=7, ha="center", color="red"
                        )
            else:
                # Fallback: dados direto do trace Plotly
                trace = traces[0]
                ax.plot(trace.x, trace.y,
                        color="#1f77b4", linewidth=1.2,
                        label=getattr(trace, "name", "Espectro"))
                nome_pl = getattr(trace, "name", "Espectro")

            ax.set_xlabel("Número de Onda (cm⁻¹)", fontsize=11)
            ax.set_ylabel(label_y, fontsize=11)
            ax.set_title(f"Espectro FTIR — {nome_pl}", fontsize=13)
            ax.set_xlim(WN_MAX, WN_MIN)   # 4000 → 500
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()

        # ── Salva em buffer e retorna bytes ───────────────────────
        buf = io.BytesIO()
        fig_mpl.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
        plt.close(fig_mpl)
        buf.seek(0)

        logger.debug("PNG gerado via matplotlib (%d trace(s)).", n)
        return buf.getvalue()

    except Exception as e:
        logger.warning("grafico_para_png falhou: %s", e)
        return None

# ==============================
# GERAR PDF
# ==============================
def gerar_pdf(df: pd.DataFrame,
              fig: go.Figure,
              picos: pd.DataFrame,
              nome_amostra: str,
              data_analise: str,
              modo_analise: str,
              tipo_analise: str,
              detalhes: str,
              show_abs: bool,
              logo_bytes: bytes = None,
              identificacao: dict = None) -> bytes | None:

    if not HAS_REPORTLAB:
        return None

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()
    style_titulo = ParagraphStyle(
        "Titulo", parent=styles["Title"],
        fontSize=16, spaceAfter=6, alignment=TA_CENTER
    )
    style_subtitulo = ParagraphStyle(
        "Subtitulo", parent=styles["Heading2"],
        fontSize=12, spaceAfter=4
    )
    style_normal = ParagraphStyle(
        "Normal2", parent=styles["Normal"],
        fontSize=10, spaceAfter=3, alignment=TA_JUSTIFY
    )
    style_rodape = ParagraphStyle(
        "Rodape", parent=styles["Normal"],
        fontSize=8, textColor=colors.grey
    )

    elementos = []

    # ── Logo ─────────────────────────────────────────────────────────
    if logo_bytes:
        try:
            logo_io  = io.BytesIO(logo_bytes)
            logo_img = Image(logo_io, width=4*cm, height=2*cm)
            logo_img.hAlign = "CENTER"
            elementos.append(logo_img)
            elementos.append(Spacer(1, 0.3*cm))
        except Exception as e:
            logger.warning("Logo falhou: %s", e)

    # ── Cabeçalho ────────────────────────────────────────────────────
    elementos.append(Paragraph("Relatório de Análise FTIR", style_titulo))
    elementos.append(HRFlowable(width="100%", thickness=1,
                                color=colors.darkblue))
    elementos.append(Spacer(1, 0.4*cm))

    # ── Tabela de metadados ──────────────────────────────────────────
    meta = [
        ["Amostra:",       nome_amostra],
        ["Data/Hora:",     data_analise],
        ["Modo:",          modo_analise],
        ["Tipo:",          tipo_analise],
        ["Nº de pontos:",  str(len(df))],
        ["Faixa WN:",
         f"{df['Wavenumber'].min():.0f}–{df['Wavenumber'].max():.0f} cm⁻¹"],
    ]
    t_meta = Table(meta, colWidths=[4*cm, 13*cm])
    t_meta.setStyle(TableStyle([
        ("FONTNAME",    (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1),
         [colors.whitesmoke, colors.white]),
    ]))
    elementos.append(t_meta)
    elementos.append(Spacer(1, 0.3*cm))

    # ── Detalhes ─────────────────────────────────────────────────────
    if detalhes.strip():
        elementos.append(Paragraph("Observações:", style_subtitulo))
        elementos.append(Paragraph(detalhes, style_normal))
        elementos.append(Spacer(1, 0.3*cm))

    # ── Identificação automática ─────────────────────────────────────
    if identificacao and identificacao.get("melhor"):
        elementos.append(Paragraph("Identificação Automática:", style_subtitulo))
        score_pct = identificacao["score"] * 100
        elementos.append(Paragraph(
            f"<b>Composto mais provável:</b> {identificacao['melhor']} "
            f"(similaridade: {score_pct:.0f}%)",
            style_normal
        ))
        elementos.append(Paragraph(
            identificacao.get("descricao", ""), style_normal
        ))
        elementos.append(Spacer(1, 0.3*cm))

    # ── Gráfico ──────────────────────────────────────────────────────
    elementos.append(Paragraph("Espectro FTIR:", style_subtitulo))
    png_bytes = grafico_para_png(fig, show_abs, width=1200, height=500)
    if png_bytes:
        img_io  = io.BytesIO(png_bytes)
        img_obj = Image(img_io, width=17*cm, height=7*cm)
        elementos.append(img_obj)
    else:
        elementos.append(Paragraph(
            "⚠️ Instale kaleido para incluir o gráfico: pip install kaleido",
            style_normal
        ))
    elementos.append(Spacer(1, 0.4*cm))

    # ── Tabela de picos ──────────────────────────────────────────────
    if picos is not None and not picos.empty:
        elementos.append(Paragraph("Picos Detectados:", style_subtitulo))
        header = ["Nº de Onda (cm⁻¹)", "Absorbância", "Transmitância",
                  "Proeminência", "Atribuição"]
        rows   = [header]
        for _, row in picos.sort_values("Wavenumber",
                                        ascending=False).iterrows():
            rows.append([
                f"{row['Wavenumber']:.1f}",
                f"{row['Absorbancia']:.4f}",
                f"{row['Transmitancia']:.4f}",
                f"{row['Prominence']:.4f}",
                str(row["Ligacao"])[:55],
            ])

        t_picos = Table(rows, colWidths=[3.2*cm, 2.5*cm, 2.8*cm,
                                          2.5*cm, 6*cm])
        t_picos.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR",   (0, 0), (-1, 0), colors.white),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.lightgrey]),
            ("GRID",        (0, 0), (-1, -1), 0.3, colors.grey),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        elementos.append(t_picos)

    # ── Rodapé ───────────────────────────────────────────────────────
    elementos.append(Spacer(1, 0.5*cm))
    elementos.append(HRFlowable(width="100%", thickness=0.5,
                                color=colors.grey))
    elementos.append(Paragraph(
        f"Gerado em {data_analise} | Sistema de Análise FTIR",
        style_rodape
    ))

    doc.build(elementos)
    buf.seek(0)
    return buf.getvalue()


# ==============================
# SESSION STATE
# ==============================
defaults = {
    "df_atual":                  None,
    "picos_atuais":              None,
    "nome_analise":              "Espectro",
    "last_uploaded_file_hash":   None,
    "texto_entrada":             "",
    "show_abs_main_plot":        True,
    "show_abs_png_download":     True,
    "show_abs_pdf_report":       True,
    "tipo_analise_pdf":          "Transmitância / Absorbância",
    "detalhes_analise_pdf":      "",
    "proeminencia_min_slider":   0.02,
    "distancia_min_slider":      10,
    "suavizar":                  False,
    "window_sg":                 11,
    "aplicar_baseline":          False,
    "refs_comparacao":           [],
    "espectros_comparacao":      {},
    "logo_bytes":                None,
    "tema_escuro":               False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==============================
# SIDEBAR
# ==============================
with st.sidebar:
    st.title("⚙️ Configurações")

    st.session_state["nome_analise"] = st.text_input(
        "Nome da Análise",
        value=st.session_state["nome_analise"]
    )

    st.session_state["tema_escuro"] = st.checkbox(
        "🌙 Tema Escuro",
        value=st.session_state["tema_escuro"]
    )

    st.markdown("---")
    st.subheader("🔎 Detecção de Picos")
    st.session_state["proeminencia_min_slider"] = st.slider(
        "Proeminência Mínima",
        min_value=0.001, max_value=0.5,
        value=st.session_state["proeminencia_min_slider"],
        step=0.001, format="%.3f"
    )
    st.session_state["distancia_min_slider"] = st.slider(
        "Distância Mínima (pontos)",
        min_value=1, max_value=50,
        value=st.session_state["distancia_min_slider"],
        step=1
    )
    if st.button("🔄 Re-detectar Picos"):
        if st.session_state["df_atual"] is not None:
            try:
                st.session_state["picos_atuais"] = detectar_picos(
                    st.session_state["df_atual"],
                    proeminencia_min=st.session_state["proeminencia_min_slider"],
                    distancia_min=st.session_state["distancia_min_slider"]
                )
                st.sidebar.success("✅ Picos re-detectados!")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Erro: {e}")
        else:
            st.sidebar.warning("Carregue dados primeiro.")

    st.markdown("---")
    st.subheader("📈 Pré-processamento")
    st.session_state["suavizar"] = st.checkbox(
        "Suavização (Savitzky-Golay)",
        value=st.session_state["suavizar"]
    )
    if st.session_state["suavizar"]:
        st.session_state["window_sg"] = st.slider(
            "Janela SG",
            min_value=5, max_value=51,
            value=st.session_state["window_sg"],
            step=2
        )
    st.session_state["aplicar_baseline"] = st.checkbox(
        "Correção de Baseline (ALS)",
        value=st.session_state["aplicar_baseline"]
    )

    st.markdown("---")
    st.subheader("🆚 Linhas de Referência")
    st.session_state["refs_comparacao"] = st.multiselect(
        "Adicionar ao gráfico:",
        options=list(REFERENCE_SPECTRA.keys()),
        default=st.session_state["refs_comparacao"]
    )

    st.markdown("---")
    st.subheader("🖼️ Logo da Instituição")
    logo_upload = st.file_uploader(
        "Carregar logo (.png/.jpg)",
        type=["png", "jpg", "jpeg"],
        key="logo_uploader"
    )
    if logo_upload is not None:
        st.session_state["logo_bytes"] = logo_upload.getvalue()
        st.image(st.session_state["logo_bytes"], width=140)


# ==============================
# ABAS PRINCIPAIS
# ==============================
aba_analise, aba_comparar, aba_identificar, aba_razao = st.tabs([
    "📊 Análise Individual",
    "🆚 Comparação de Espectros",
    "🔍 Identificação de Compostos",
    "📐 Razão entre Bandas",
])


# ════════════════════════════════════════════════════════════════════
# ABA 1 — ANÁLISE INDIVIDUAL
# ════════════════════════════════════════════════════════════════════
with aba_analise:
    col_up, col_man = st.columns([1, 1])

    with col_up:
        st.subheader("📂 Carregar Arquivo")
        uploaded_file = st.file_uploader(
            "CSV, TXT ou XLSX",
            type=["csv", "txt", "xlsx"]
        )
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            file_hash  = hashlib.md5(file_bytes).hexdigest()
            if file_hash != st.session_state["last_uploaded_file_hash"]:
                ft = uploaded_file.name.rsplit('.', 1)[-1].lower()
                st.session_state["nome_analise"] = \
                    uploaded_file.name.rsplit('.', 1)[0]
                with st.spinner("Processando..."):
                    try:
                        df_proc = parse_spectrum_from_csv_xlsx(
                            io.BytesIO(file_bytes), ft
                        )
                        st.session_state["df_atual"] = df_proc
                        st.session_state["picos_atuais"] = detectar_picos(
                            df_proc,
                            st.session_state["proeminencia_min_slider"],
                            st.session_state["distancia_min_slider"]
                        )
                        st.session_state["last_uploaded_file_hash"] = file_hash
                        st.success(
                            f"✅ **{uploaded_file.name}** — "
                            f"**{len(df_proc)}** pontos | "
                            f"**{df_proc['Wavenumber'].min():.0f}**–"
                            f"**{df_proc['Wavenumber'].max():.0f}** cm⁻¹"
                        )
                        st.rerun()
                    except Exception as e:
                        st.error(f"❌ {e}")
                        with st.expander("🔍 Prévia do arquivo"):
                            preview = file_bytes[:600].decode(
                                'utf-8', errors='replace')
                            st.code(preview, language=None)
                        st.session_state["df_atual"]     = None
                        st.session_state["picos_atuais"] = None
                        st.session_state["last_uploaded_file_hash"] = None

    with col_man:
        st.subheader("✏️ Entrada Manual")
        manual_text = st.text_area(
            "Cole dados: número_de_onda<sep>valor",
            height=160,
            value=st.session_state["texto_entrada"],
            key="manual_text_input"
        )
        if st.button("▶️ Analisar Dados Manuais"):
            if manual_text.strip():
                try:
                    df_proc = parse_spectrum_from_text(manual_text)
                    st.session_state["df_atual"] = df_proc
                    st.session_state["picos_atuais"] = detectar_picos(
                        df_proc,
                        st.session_state["proeminencia_min_slider"],
                        st.session_state["distancia_min_slider"]
                    )
                    st.session_state["nome_analise"]          = "Dados Manuais"
                    st.session_state["last_uploaded_file_hash"] = None
                    st.session_state["texto_entrada"]         = manual_text
                    st.success(f"✅ {len(df_proc)} pontos analisados!")
                    st.rerun()
                except ValueError as e:
                    st.error(f"❌ {e}")
            else:
                st.warning("Insira dados antes de analisar.")

    # ── Gráfico e resultados ─────────────────────────────────────────
    df_atual     = st.session_state["df_atual"]
    picos_atuais = st.session_state["picos_atuais"]

    if df_atual is not None and picos_atuais is not None:
        show_abs = st.checkbox(
            "Exibir Absorbância",
            value=st.session_state["show_abs_main_plot"],
            key="show_abs_main_plot"
        )
        fig = figura_ftir(
            df_atual, picos_atuais,
            st.session_state["nome_analise"],
            show_absorbance=show_abs,
            suavizar=st.session_state["suavizar"],
            window_sg=st.session_state["window_sg"],
            aplicar_baseline=st.session_state["aplicar_baseline"],
            comparar_refs=st.session_state["refs_comparacao"],
            tema_escuro=st.session_state["tema_escuro"]
        )
        st.plotly_chart(fig, use_container_width=True)

        if st.button("➕ Adicionar à Comparação"):
            nome_c = st.session_state["nome_analise"]
            st.session_state["espectros_comparacao"][nome_c] = df_atual.copy()
            st.success(f"'{nome_c}' adicionado à comparação!")

        # Tabela de picos
        st.subheader("📋 Picos Detectados")
        if not picos_atuais.empty:
            st.dataframe(
                picos_atuais[["Wavenumber", "Absorbancia",
                              "Transmitancia", "Ligacao", "Prominence"]]
                .sort_values("Wavenumber", ascending=False)
                .reset_index(drop=True),
                use_container_width=True
            )
        else:
            st.info("Nenhum pico detectado. Reduza a Proeminência Mínima.")

        # Exportações
        st.subheader("💾 Exportações")
        col_png, col_csv = st.columns(2)
        with col_png:
            show_abs_png = st.checkbox(
                "Absorbância para PNG",
                value=st.session_state["show_abs_png_download"],
                key="show_abs_png_download"
            )
            fig_png   = figura_ftir(
                df_atual, picos_atuais,
                st.session_state["nome_analise"],
                show_absorbance=show_abs_png,
                suavizar=st.session_state["suavizar"],
                window_sg=st.session_state["window_sg"],
                aplicar_baseline=st.session_state["aplicar_baseline"],
                tema_escuro=st.session_state["tema_escuro"]
            )
            png_bytes = grafico_para_png(fig_png, show_abs_png)
            if png_bytes:
                st.download_button(
                    "⬇️ Baixar PNG",
                    data=png_bytes,
                    file_name=f"{st.session_state['nome_analise']}_ftir.png",
                    mime="image/png"
                )
            else:
                st.info("`pip install kaleido`")

        with col_csv:
            csv_data = df_atual.to_csv(index=False).encode('utf-8')
            st.download_button(
                "⬇️ Dados Brutos (CSV)",
                data=csv_data,
                file_name=f"{st.session_state['nome_analise']}_dados.csv",
                mime="text/csv"
            )

        # Relatório PDF
        st.subheader("📄 Relatório PDF")
        with st.expander("⚙️ Configurações do Relatório"):
            nome_pdf     = st.text_input(
                "Nome da Amostra",
                value=st.session_state["nome_analise"],
                key="nome_amostra_pdf"
            )
            modo_pdf     = st.text_input(
                "Modo de Análise", value="FTIR-ATR",
                key="modo_analise_pdf"
            )
            tipo_pdf     = st.text_input(
                "Tipo de Análise",
                value=st.session_state["tipo_analise_pdf"],
                key="tipo_analise_pdf"
            )
            detalhes_pdf = st.text_area(
                "Detalhes / Observações",
                value=st.session_state["detalhes_analise_pdf"],
                key="detalhes_analise_pdf"
            )
            show_abs_pdf = st.checkbox(
                "Absorbância no PDF",
                value=st.session_state["show_abs_pdf_report"],
                key="show_abs_pdf_report"
            )

        id_result = (identificar_amostra(picos_atuais)
                     if not picos_atuais.empty else None)

        if HAS_REPORTLAB:
            pdf_buf = gerar_pdf(
                df_atual, fig, picos_atuais,
                nome_pdf,
                datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                modo_pdf, tipo_pdf, detalhes_pdf,
                show_abs_pdf,
                logo_bytes=st.session_state["logo_bytes"],
                identificacao=id_result
            )
            if pdf_buf:
                st.download_button(
                    "⬇️ Gerar Relatório PDF",
                    data=pdf_buf,
                    file_name=f"{nome_pdf}_relatorio_ftir.pdf",
                    mime="application/pdf"
                )
        else:
            st.warning("`pip install reportlab`")

    else:
        st.info(
            "👆 Carregue um arquivo **CSV / TXT / XLSX** "
            "ou cole dados manualmente.\n\n"
            "**Formato aceito:**\n"
            "```\n3.992123e+002,0.000000e+000\n4000.0  98.5\n```"
        )


# ════════════════════════════════════════════════════════════════════
# ABA 2 — COMPARAÇÃO DE ESPECTROS
# ════════════════════════════════════════════════════════════════════
with aba_comparar:
    st.subheader("🆚 Comparação de Múltiplos Espectros")

    espectros = st.session_state["espectros_comparacao"]

    # Upload extra direto nesta aba
    extras_upload = st.file_uploader(
        "Carregar espectros adicionais",
        type=["csv", "txt", "xlsx"],
        accept_multiple_files=True,
        key="upload_extras"
    )
    if extras_upload:
        for i, uf in enumerate(extras_upload):
            try:
                fb       = uf.getvalue()
                ft       = uf.name.rsplit('.', 1)[-1].lower()
                df_extra = parse_spectrum_from_csv_xlsx(io.BytesIO(fb), ft)
                nome_e   = uf.name.rsplit('.', 1)[0]
                if nome_e not in espectros:
                    espectros[nome_e] = df_extra
                    st.success(f"✅ '{nome_e}' adicionado.")
            except Exception as e:
                st.error(f"❌ '{uf.name}': {e}")
        st.session_state["espectros_comparacao"] = espectros

    if len(espectros) >= 2:
        show_abs_comp = st.checkbox(
            "Absorbância na comparação",
            value=False,
            key="show_abs_comp"
        )
        fig_comp = figura_comparativa(
            espectros,
            show_absorbance=show_abs_comp,
            tema_escuro=st.session_state["tema_escuro"]
        )
        st.plotly_chart(fig_comp, use_container_width=True)

        png_comp = grafico_para_png(fig_comp, show_abs_comp)
        if png_comp:
            st.download_button(
                "⬇️ PNG da Comparação",
                data=png_comp,
                file_name="comparacao_ftir.png",
                mime="image/png"
            )

        st.markdown("**Espectros carregados:**")
        for nome_e in list(espectros.keys()):
            col_n, col_r = st.columns([5, 1])
            col_n.write(f"• {nome_e} — {len(espectros[nome_e])} pontos")
            if col_r.button("🗑️", key=f"del_{nome_e}"):
                del st.session_state["espectros_comparacao"][nome_e]
                st.rerun()

    elif len(espectros) == 1:
        st.info("Adicione pelo menos **2 espectros** para comparar.")
    else:
        st.info(
            "Use o botão **➕ Adicionar à Comparação** na aba "
            "Análise Individual, ou carregue arquivos aqui."
        )


# ════════════════════════════════════════════════════════════════════
# ABA 3 — IDENTIFICAÇÃO DE COMPOSTOS
# ════════════════════════════════════════════════════════════════════
with aba_identificar:
    st.subheader("🔍 Identificação Automática de Compostos")

    if st.session_state["picos_atuais"] is None:
        st.warning("Carregue um espectro na aba **Análise Individual** primeiro.")
    elif st.session_state["picos_atuais"].empty:
        st.warning("Nenhum pico detectado. Reduza a Proeminência Mínima.")
    else:
        resultado = identificar_amostra(st.session_state["picos_atuais"])

        if resultado:
            melhor = resultado["melhor"]
            score  = resultado["score"] * 100
            cor_ref = REFERENCE_SPECTRA[melhor]["cor"]

            st.markdown(
                f"### 🏆 Composto mais provável: "
                f"<span style='color:{cor_ref}'>{melhor}</span>",
                unsafe_allow_html=True
            )
            st.markdown(
                f"**Similaridade:** `{score:.0f}%`"
            )
            st.info(REFERENCE_SPECTRA[melhor]["descricao"])

            st.markdown("---")
            st.markdown("#### Scores de todos os compostos:")

            scores_df = pd.DataFrame([
                {"Composto": k, "Similaridade (%)": round(v * 100, 1)}
                for k, v in resultado["scores"].items()
            ]).sort_values("Similaridade (%)", ascending=False)

            st.dataframe(scores_df, use_container_width=True)

            # Gráfico de barras dos scores
            fig_scores = go.Figure(go.Bar(
                x=scores_df["Composto"],
                y=scores_df["Similaridade (%)"],
                marker_color=[
                    REFERENCE_SPECTRA[c]["cor"]
                    for c in scores_df["Composto"]
                ]
            ))
            fig_scores.update_layout(
                title="Similaridade com Compostos de Referência",
                xaxis_title="Composto",
                yaxis_title="Similaridade (%)",
                yaxis_range=[0, 100],
                height=380,
                template=(
                    "plotly_dark"
                    if st.session_state["tema_escuro"]
                    else "plotly_white"
                )
            )
            st.plotly_chart(fig_scores, use_container_width=True)


# ════════════════════════════════════════════════════════════════════
# ABA 4 — RAZÃO ENTRE BANDAS
# ════════════════════════════════════════════════════════════════════
with aba_razao:
    st.subheader("📐 Razão entre Bandas Espectrais")

    if st.session_state["df_atual"] is None:
        st.warning("Carregue um espectro primeiro.")
    else:
        df_r = st.session_state["df_atual"]

        st.markdown(
            "Calcula **A₁ / A₂** (absorbância máxima na janela definida)."
        )

        # Razões pré-definidas relevantes para PU/Zeólita/Cobre
        razoes_pre = {
            "A₁₇₂₀ / A₁₅₃₀  — C=O uretano / N–H ureia":
                ((1700, 1750), (1500, 1560)),
            "A₁₁₀₀ / A₁₇₂₀  — Si–O–Si / C=O (PU+Zeólita)":
                ((1050, 1150), (1700, 1750)),
            "A₃₃₀₀ / A₁₇₂₀  — O–H,N–H / C=O":
                ((3200, 3500), (1700, 1750)),
            "A₄₅₀  / A₁₇₂₀  — Cu–N,Cu–P / C=O (PU+Cu)":
                ((430, 490),   (1700, 1750)),
            "A₁₀₅₀ / A₁₇₂₀  — P–O / C=O (TMP)":
                ((950, 1100),  (1700, 1750)),
        }

        resultados = []
        for desc, (bn, bd) in razoes_pre.items():
            val = calcular_razao_bandas(df_r, bn, bd)
            resultados.append({
                "Razão":             desc,
                "Numerador (cm⁻¹)":  f"{bn[0]}–{bn[1]}",
                "Denominador (cm⁻¹)": f"{bd[0]}–{bd[1]}",
                "Valor":             f"{val:.4f}" if not np.isnan(val) else "—",
            })
        st.dataframe(pd.DataFrame(resultados), use_container_width=True)

        st.markdown("---")
        st.markdown("#### ✏️ Razão Personalizada")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Banda Numeradora**")
            rn_min = st.number_input("Mín. (cm⁻¹)", value=1700, key="rn_min")
            rn_max = st.number_input("Máx. (cm⁻¹)", value=1750, key="rn_max")
        with c2:
            st.markdown("**Banda Denominadora**")
            rd_min = st.number_input("Mín. (cm⁻¹)", value=1500, key="rd_min")
            rd_max = st.number_input("Máx. (cm⁻¹)", value=1560, key="rd_max")

        if st.button("🔢 Calcular Razão"):
            val_c = calcular_razao_bandas(
                df_r, (rn_min, rn_max), (rd_min, rd_max)
            )
            if np.isnan(val_c):
                st.error("Uma das bandas não possui dados no intervalo.")
            else:
                st.success(
                    f"**A({rn_min}–{rn_max}) / "
                    f"A({rd_min}–{rd_max}) = {val_c:.4f}**"
                )
