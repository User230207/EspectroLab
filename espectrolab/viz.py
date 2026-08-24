"""Reproducible visualizations for FTIR spectra (Plotly backend).

Visualization functions are decoupled from the Streamlit UI: they return
``plotly.graph_objects.Figure`` objects so they can be embedded in an app,
a notebook, or saved. Scientific transforms (baseline, smoothing, ATR)
must be applied *before* calling these functions — viz never alters data.
"""

from __future__ import annotations

import numpy as np

from .constants import SAMPLE_PALETTE, WN_MAX, WN_MIN
from .io import Spectrum


def _require_plotly():
    """Import plotly lazily so the scientific core imports without it.

    The ``viz`` module is the only plotly-dependent part of the package;
    keeping its import lazy lets ``import espectrolab`` and the test suite
    run in environments where plotly is not installed (e.g. CI with only
    the core deps).
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Plotly is required for visualization. Install with "
            "`uv sync --extra viz` or `pip install plotly`."
        ) from exc
    return go, make_subplots


def spectrum_figure(spec: Spectrum, peaks: object | None = None,
                    title: str = "Espectro FTIR", show_absorbance: bool = True,
                    color: str = "#1f77b4", dark: bool = False):
    """Single-spectrum figure (FTIR: absorbance/transmittance).

    For non-FTIR techniques use :func:`signal_figure`, which plots the
    technique's native signal.
    """
    col = "Absorbancia" if show_absorbance else "Transmitancia"
    df = spec.df.sort_values("Wavenumber", ascending=False).reset_index(drop=True)
    y = df[col].values if hasattr(df, "columns") else spec.absorbance
    if col == "Transmitancia":
        y = spec.transmittance[np.argsort(spec.wavenumber)[::-1]]
    else:
        y = spec.absorbance[np.argsort(spec.wavenumber)[::-1]]

    go, _ = _require_plotly()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["Wavenumber"].values, y=y, mode="lines",
        name=title, line=dict(color=color, width=1.5),
    ))

    if peaks is not None and not getattr(peaks, "empty", True):
        pk = peaks.sort_values("Wavenumber", ascending=False).reset_index(drop=True)
        ycol = "Absorbancia" if "Absorbancia" in pk.columns else col
        # Use hover (tooltip) for per-peak readout so labels never overlap;
        # show a static text label only for the strongest peaks.
        pk_top = pk.nlargest(8, "Prominence") if "Prominence" in pk.columns else pk.head(8)
        fig.add_trace(go.Scatter(
            x=pk["Wavenumber"].values,
            y=pk[ycol].values if ycol in pk else pk["Absorbancia"].values,
            mode="markers", name="Picos",
            marker=dict(color="red", size=7, symbol="triangle-down"),
            customdata=np.stack([
                pk["Wavenumber"].values,
                pk[ycol].values if ycol in pk else pk["Absorbancia"].values,
                pk["Ligacao"].values if "Ligacao" in pk.columns else [""] * len(pk),
            ], axis=-1),
            hovertemplate=(
                "Pico<br>ν = %{customdata[0]:.0f} cm⁻¹<br>"
                "A = %{customdata[1]:.4f}<br>%{customdata[2]}<extra></extra>"
            ),
        ))
        fig.add_trace(go.Scatter(
            x=pk_top["Wavenumber"].values,
            y=pk_top[ycol].values if ycol in pk_top else pk_top["Absorbancia"].values,
            mode="text", name="Rótulos",
            text=[f"{wn:.0f}" for wn in pk_top["Wavenumber"].values],
            textposition="top center", textfont=dict(size=9, color="red"),
            hoverinfo="skip", showlegend=False,
        ))

    template = "plotly_dark" if dark else "plotly_white"
    layout = dict(
        title=dict(text=f"Espectro FTIR — {title}", font=dict(size=16)),
        xaxis=dict(title="Número de Onda (cm⁻¹)", range=[WN_MAX, WN_MIN],
                   tickmode="linear", dtick=500, showgrid=True,
                   gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(title="Absorbância (u.a.)" if show_absorbance else "Transmitância",
                   showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        template=template, legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=520, margin=dict(l=60, r=30, t=80, b=60),
    )
    if dark:
        layout.update(paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                      font=dict(color="#fafafa"))
    fig.update_layout(**layout)
    return fig


def comparison_figure(spectra: dict[str, Spectrum],
                      show_absorbance: bool = False,
                      dark: bool = False):
    """Stacked, x-axis-shared comparison of several spectra.

    Uses each spectrum's native ``signal`` (absorbance for FTIR, raw
    intensity otherwise) and the axis labels of its technique backend.
    """
    from .techniques import get_backend
    names = list(spectra.keys())
    n = len(names)
    altura = max(400, n * 200)
    go, make_subplots = _require_plotly()
    fig = make_subplots(
        rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=names,
    )
    be0 = get_backend(next(iter(spectra.values())).technique)
    for i, name in enumerate(names):
        spec = spectra[name]
        be = get_backend(spec.technique)
        color = SAMPLE_PALETTE[i % len(SAMPLE_PALETTE)]
        order = np.argsort(spec.wavenumber)[::-1]
        y = spec.signal[order]
        fig.add_trace(
            go.Scatter(x=spec.wavenumber[order], y=y, mode="lines",
                       name=name, line=dict(color=color, width=1.5)),
            row=i + 1, col=1,
        )
        fig.update_yaxes(
            title_text=be.y_label,
            title_font=dict(size=10), showgrid=True,
            gridcolor="rgba(128,128,128,0.2)", row=i + 1, col=1,
        )
    fig.update_xaxes(
        title_text=be0.x_label, range=[be0.x_max, be0.x_min],
        tickmode="linear", dtick=500, showgrid=True,
        gridcolor="rgba(128,128,128,0.2)", row=n, col=1,
    )
    fig.update_layout(
        title=dict(text="Comparação de Espectros", font=dict(size=16)),
        height=altura, template="plotly_dark" if dark else "plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=70, r=30, t=80, b=60),
    )
    return fig


def overlay_figure(spectra: dict[str, Spectrum],
                   show_absorbance: bool = False,
                   dark: bool = False):
    """Overlaid comparison of several spectra on a single shared axis.

    All spectra are plotted on the same axes (same wavenumber range as the
    single-spectrum view), each in its own color, so band shifts between
    samples are directly visible. Uses each spectrum's native signal.
    """
    from .techniques import get_backend
    go, _ = _require_plotly()
    fig = go.Figure()
    if spectra:
        be0 = get_backend(next(iter(spectra.values())).technique)
    else:
        be0 = get_backend("ftir")
    for i, (name, spec) in enumerate(spectra.items()):
        color = SAMPLE_PALETTE[i % len(SAMPLE_PALETTE)]
        order = np.argsort(spec.wavenumber)[::-1]
        y = spec.signal[order]
        fig.add_trace(go.Scatter(
            x=spec.wavenumber[order], y=y, mode="lines",
            name=name, line=dict(color=color, width=1.5),
        ))
    if spectra:
        xmin_all = float(min(s.wavenumber.min() for s in spectra.values()))
        xmax_all = float(max(s.wavenumber.max() for s in spectra.values()))
    else:
        xmin_all, xmax_all = be0.x_min, be0.x_max
    fig.update_layout(
        title=dict(text="Comparação de Espectros (sobrepostos)", font=dict(size=16)),
        xaxis=dict(title=be0.x_label, range=[xmax_all, xmin_all],
                   tickmode="linear", dtick=500, showgrid=True,
                   gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(title=be0.y_label, showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        template="plotly_dark" if dark else "plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=520, margin=dict(l=60, r=30, t=80, b=60),
    )
    return fig


def _comparison_figure_mpl(specs: dict[str, Spectrum], show_absorbance: bool,
                          dark: bool, stacked: bool, figsize: tuple[float, float]):
    """Matplotlib backend for comparison figures (PNG/PDF export)."""
    from .techniques import get_backend
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for PNG/PDF export. Install with "
            "`uv sync --extra viz` or `pip install matplotlib`."
        ) from exc
    if dark:
        matplotlib.style.use("dark_background")
    n = len(specs)
    be0 = get_backend(next(iter(specs.values())).technique) if specs else get_backend("ftir")
    if specs:
        xmin_all = float(min(s.wavenumber.min() for s in specs.values()))
        xmax_all = float(max(s.wavenumber.max() for s in specs.values()))
    else:
        xmin_all, xmax_all = be0.x_min, be0.x_max
    if stacked:
        fig, axes = plt.subplots(n, 1, figsize=figsize, sharex=True)
        if n == 1:
            axes = [axes]
        for ax, (name, spec) in zip(axes, specs.items(), strict=False):
            order = np.argsort(spec.wavenumber)[::-1]
            y = spec.signal[order]
            be = get_backend(spec.technique)
            ax.plot(spec.wavenumber[order], y, color="#1f77b4", linewidth=1.2)
            ax.set_title(name, fontsize=10)
            ax.set_xlim(xmax_all, xmin_all)
            ax.grid(True, alpha=0.25)
            ax.set_ylabel(be.y_label, fontsize=8)
        axes[-1].set_xlabel(be0.x_label)
    else:
        fig, ax = plt.subplots(figsize=figsize)
        for i, (name, spec) in enumerate(specs.items()):
            color = SAMPLE_PALETTE[i % len(SAMPLE_PALETTE)]
            order = np.argsort(spec.wavenumber)[::-1]
            y = spec.signal[order]
            ax.plot(spec.wavenumber[order], y, color=color, linewidth=1.2, label=name)
        ax.set_xlim(xmax_all, xmin_all)
        ax.set_xlabel(be0.x_label)
        ax.set_ylabel(be0.y_label)
        ax.set_title("Comparação de Espectros")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def comparison_figure_mpl(specs: dict[str, Spectrum], show_absorbance: bool = False,
                          dark: bool = False, figsize: tuple[float, float] = (10, 8)):
    """Stacked matplotlib comparison (for export)."""
    return _comparison_figure_mpl(specs, show_absorbance, dark, stacked=True, figsize=figsize)


def overlay_figure_mpl(specs: dict[str, Spectrum], show_absorbance: bool = False,
                       dark: bool = False, figsize: tuple[float, float] = (10, 5)):
    """Overlaid matplotlib comparison (for export)."""
    return _comparison_figure_mpl(specs, show_absorbance, dark, stacked=False, figsize=figsize)


def spectrum_figure_mpl(spec: Spectrum, peaks: object | None = None,
                        title: str = "Espectro FTIR", show_absorbance: bool = True,
                        dark: bool = False, figsize: tuple[float, float] = (10, 5)):
    """Matplotlib rendition of a spectrum (for PNG/PDF export).

    Mirrors ``spectrum_figure`` but uses matplotlib so it renders without a
    headless browser. Returns a ``matplotlib.figure.Figure``.
    """
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for PNG/PDF export. Install with "
            "`uv sync --extra viz` or `pip install matplotlib`."
        ) from exc
    if dark:
        matplotlib.style.use("dark_background")
    col = "Absorbancia" if show_absorbance else "Transmitancia"
    order = np.argsort(spec.wavenumber)[::-1]
    x = spec.wavenumber[order]
    y = spec.absorbance[order] if show_absorbance else spec.transmittance[order]
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, y, color="#1f77b4", linewidth=1.2)
    ax.set_xlabel("Número de Onda (cm⁻¹)")
    ax.set_ylabel("Absorbância (u.a.)" if show_absorbance else "Transmitância")
    ax.set_title(f"Espectro FTIR — {title}")
    ax.set_xlim(WN_MAX, WN_MIN)
    ax.grid(True, alpha=0.25)
    if peaks is not None and not getattr(peaks, "empty", True):
        pk = peaks.sort_values("Wavenumber", ascending=False)
        ycol = "Absorbancia" if "Absorbancia" in pk.columns else col
        ax.scatter(pk["Wavenumber"].values,
                   pk[ycol].values if ycol in pk else pk["Absorbancia"].values,
                   color="red", s=20, zorder=5)
        top = pk.nlargest(8, "Prominence") if "Prominence" in pk.columns else pk.head(8)
        for _, r in top.iterrows():
            ax.annotate(f"{r['Wavenumber']:.0f}",
                        (r["Wavenumber"], r[ycol] if ycol in pk else r["Absorbancia"]),
                        textcoords="offset points", xytext=(0, 4), fontsize=8,
                        color="red", ha="center")
    fig.tight_layout()
    return fig


def signal_figure(spec: Spectrum, peaks: object | None = None,
                  title: str = "Espectro", dark: bool = False,
                  backend: object | None = None):
    """Technique-agnostic single-spectrum figure.

    Plots ``spec.signal`` (absorbance for FTIR, raw intensity otherwise) with
    axis labels taken from the technique ``backend``.
    """
    from .techniques import get_backend
    be = backend or get_backend(spec.technique)
    order = np.argsort(spec.wavenumber)[::-1]
    x = spec.wavenumber[order]
    y = spec.signal[order]
    go, _ = _require_plotly()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=title,
                             line=dict(color="#1f77b4", width=1.5)))
    if peaks is not None and not getattr(peaks, "empty", True):
        pk = peaks.sort_values("Wavenumber", ascending=False)
        fig.add_trace(go.Scatter(
            x=pk["Wavenumber"].values, y=pk["Absorbancia"].values,
            mode="markers+text", name="Picos",
            marker=dict(color="red", size=7),
            text=pk["Wavenumber"].astype(int).astype(str),
            textposition="top center", textfont=dict(color="red", size=9),
            hovertemplate="ν=%{x} cm⁻¹<br>A=%{y}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text=f"{be.name} — {title}", font=dict(size=16)),
        xaxis=dict(title=be.x_label,
                   range=[float(x.max()), float(x.min())],
                   showgrid=True, gridcolor="rgba(128,128,128,0.2)",
                   tickmode="linear", dtick=500),
        yaxis=dict(title=be.y_label, showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        template="plotly_dark" if dark else "plotly_white",
        height=520, margin=dict(l=70, r=30, t=80, b=60),
    )
    return fig


def signal_figure_mpl(spec: Spectrum, peaks: object | None = None,
                      title: str = "Espectro", dark: bool = False,
                      figsize: tuple[float, float] = (10, 5),
                      backend: object | None = None):
    """Matplotlib rendition of ``signal_figure`` (for PNG/PDF export)."""
    from .techniques import get_backend
    be = backend or get_backend(spec.technique)
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for PNG/PDF export. Install with "
            "`uv sync --extra viz` or `pip install matplotlib`."
        ) from exc
    if dark:
        matplotlib.style.use("dark_background")
    order = np.argsort(spec.wavenumber)[::-1]
    x = spec.wavenumber[order]
    y = spec.signal[order]
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, y, color="#1f77b4", linewidth=1.2)
    ax.set_xlabel(be.x_label)
    ax.set_ylabel(be.y_label)
    ax.set_title(f"{be.name} — {title}")
    # Use the data's own range, not the technique's full range, so spectra
    # that don't span the whole window (e.g. Raman 100-3200 inside 100-4000)
    # aren't pushed to one side with empty margin.
    xmin, xmax = float(spec.wavenumber.min()), float(spec.wavenumber.max())
    ax.set_xlim(xmax, xmin)
    ax.grid(True, alpha=0.25)
    if peaks is not None and not getattr(peaks, "empty", True):
        pk = peaks.sort_values("Wavenumber", ascending=False)
        ax.scatter(pk["Wavenumber"].values, pk["Absorbancia"].values,
                   color="red", s=20, zorder=5)
        top = pk.nlargest(8, "Prominence") if "Prominence" in pk.columns else pk.head(8)
        for _, r in top.iterrows():
            ax.annotate(f"{r['Wavenumber']:.0f}", (r["Wavenumber"], r["Absorbancia"]),
                        textcoords="offset points", xytext=(0, 4), fontsize=8,
                        color="red", ha="center")
    fig.tight_layout()
    return fig


def tga_figure(spec: Spectrum, onsets: object | None = None,
               title: str = "TGA", dark: bool = False,
               backend: object | None = None):
    """TGA figure: mass % vs temperature (x ascending, standard convention).

    Unlike FTIR/Raman/DRX, TGA plots temperature *increasing* left→right.
    Detected onset events (from :func:`espectrolab.detect_onsets`) are
    marked at their onset temperature with the mass-loss annotated.
    """
    from .techniques import get_backend

    be = backend or get_backend(spec.technique)
    order = np.argsort(spec.wavenumber)
    x = spec.wavenumber[order]
    y = spec.signal[order]
    go, _ = _require_plotly()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=title,
                             line=dict(color="#1f77b4", width=1.5)))
    if onsets is not None and not getattr(onsets, "empty", True):
        pk = onsets.sort_values("Temperatura")
        fig.add_trace(go.Scatter(
            x=pk["Temperatura"].values, y=pk["Massa_Inicial"].values,
            mode="markers+text", name="Onsets",
            marker=dict(color="red", size=9, symbol="triangle-down"),
            text=[f"-{v:.1f}%" for v in pk["Perda_Massa"].values],
            textposition="bottom center", textfont=dict(color="red", size=9),
            hovertemplate="T=%{x} °C<br>início massa=%{y}%<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text=f"{be.name} — {title}", font=dict(size=16)),
        xaxis=dict(title=be.x_label, range=[float(x.min()), float(x.max())],
                   showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(title=be.y_label, showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        template="plotly_dark" if dark else "plotly_white",
        height=520, margin=dict(l=70, r=30, t=80, b=60),
    )
    return fig


def tga_figure_mpl(spec: Spectrum, onsets: object | None = None,
                   title: str = "TGA", dark: bool = False,
                   figsize: tuple[float, float] = (10, 5),
                   backend: object | None = None):
    """Matplotlib rendition of :func:`tga_figure` (PNG/PDF export)."""
    from .techniques import get_backend

    be = backend or get_backend(spec.technique)
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for PNG/PDF export. Install with "
            "`uv sync --extra viz` or `pip install matplotlib`."
        ) from exc
    if dark:
        matplotlib.style.use("dark_background")
    order = np.argsort(spec.wavenumber)
    x = spec.wavenumber[order]
    y = spec.signal[order]
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, y, color="#1f77b4", linewidth=1.2)
    ax.set_xlabel(be.x_label)
    ax.set_ylabel(be.y_label)
    ax.set_title(f"{be.name} — {title}")
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.grid(True, alpha=0.25)
    if onsets is not None and not getattr(onsets, "empty", True):
        pk = onsets.sort_values("Temperatura")
        ax.scatter(pk["Temperatura"].values, pk["Massa_Inicial"].values,
                   color="red", s=30, zorder=5, marker="v")
        for _, r in pk.iterrows():
            ax.annotate(f"{r['Temperatura']:.0f}°C\n-{r['Perda_Massa']:.1f}%",
                        (r["Temperatura"], r["Massa_Inicial"]),
                        textcoords="offset points", xytext=(0, -14),
                        fontsize=8, color="red", ha="center")
    fig.tight_layout()
    return fig
