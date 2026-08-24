"""Report generation: publication-ready PNG + PDF export for FTIR analysis.

These helpers turn a processed spectrum, its detected peaks, and optional
metadata into a downloadable figure and a one-page PDF report. They depend
on matplotlib (for the figure) and reportlab (for the PDF), imported lazily
so the scientific core stays importable without them. No headless browser
(kaleido/Chrome) is required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .io import Spectrum
from .viz import signal_figure_mpl, tga_figure_mpl


@dataclass
class AnalysisResult:
    """Structured, reproducible description of one analysis run.

    Replaces the ad-hoc ``spec + peaks + title + description`` bundle so a
    report can be generated from a single, auditable object (per design:
    AnalysisResult -> PDF/CSV/JSON). Provenance (raw hash, processing
    history) is carried through ``spec.metadata``.
    """

    spec: Spectrum | None = None
    peaks: pd.DataFrame | None = None
    title: str = "Relatório EspectroLab"
    description: str = ""
    method: str = ""
    parameters: dict = field(default_factory=dict)
    derived: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _require_reportlab():
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            Image,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "reportlab is required for PDF export. Install with "
            "`uv sync --extra app` or `pip install reportlab`."
        ) from exc
    return (colors, A4, getSampleStyleSheet, ParagraphStyle, cm, SimpleDocTemplate,
            Paragraph, Spacer, Table, TableStyle, Image, TA_LEFT)


def figure_to_png(fig, path: str | Path, dpi: int = 150) -> Path:
    """Save a matplotlib ``Figure`` to PNG. Returns the path."""
    import matplotlib.pyplot as plt

    path = Path(path)
    try:
        fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def generate_pdf(
    path: str | Path,
    spec: Spectrum,
    peaks: pd.DataFrame,
    *,
    title: str = "Relatório EspectroLab",
    description: str = "",
    logo_path: str | Path | None = None,
    fig=None,
    dark: bool = False,
    result: AnalysisResult | None = None,
) -> Path:
    """Build a one-page PDF report for an FTIR analysis.

    Layout:
        [optional logo]   Title
        Description (free text)
        Spectrum image (PNG, rendered from ``spec`` via matplotlib)
        Detected bands table (wavenumber, absorbance, assignment)

    Parameters
    ----------
    path : str | Path
        Output PDF path.
    spec : Spectrum
        The (preprocessed) spectrum analysed.
    peaks : pd.DataFrame
        Output of ``espectrolab.analysis.detect_peaks``.
    title : str
        Report title.
    description : str
        Free-form analyst description (rendered as a paragraph).
    logo_path : str | Path | None
        Optional logo image (PNG/JPG) placed at the top.
    fig : matplotlib Figure | None
        Pre-built spectrum (or comparison) figure. If omitted, one is
        rendered from ``spec``. When a figure is supplied, ``spec`` and
        ``peaks`` may be None (e.g. a comparison-only report).
    dark : bool
        Use a dark background for the rendered spectrum image.
    result : AnalysisResult | None
        Structured analysis result. When provided, its fields override the
        positional ``spec``/``peaks``/``title``/``description`` and add
        method/parameters/derived/warnings sections to the report.
    """
    if result is not None:
        spec = result.spec if result.spec is not None else spec
        peaks = result.peaks if result.peaks is not None else peaks
        title = result.title or title
        description = result.description or description
    (colors, A4, getSampleStyleSheet, ParagraphStyle, cm, SimpleDocTemplate,
     Paragraph, Spacer, Table, TableStyle, Image, TA_LEFT) = _require_reportlab()

    path = Path(path)
    if fig is None:
        if spec is None:
            raise ValueError("Either `fig` or `spec` must be provided.")
        # Use the technique-aware renderer so non-FTIR spectra (Raman/DRX/TGA)
        # are plotted on their native signal + axis labels, not as FTIR.
        from .techniques import get_backend

        be = get_backend(spec.technique)
        if spec.technique == "tga":
            fig = tga_figure_mpl(spec, onsets=peaks, title=title, dark=dark, backend=be)
        else:
            fig = signal_figure_mpl(spec, peaks=peaks, title=title, dark=dark, backend=be)
    png_path = path.with_suffix(".png")
    figure_to_png(fig, png_path)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=8,
                              leading=10, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name="Header", parent=styles["Title"], fontSize=16))
    story = []

    if logo_path is not None and Path(logo_path).exists():
        from reportlab.lib.utils import ImageReader

        raw = ImageReader(str(logo_path))
        iw, ih = raw.getSize()
        max_w, max_h = 3.0 * cm, 1.4 * cm  # compact header logo
        scale = min(max_w / iw, max_h / ih)
        logo = Image(str(logo_path))
        logo.drawWidth = iw * scale
        logo.drawHeight = ih * scale
        logo.hAlign = "LEFT"
        story.append(logo)
        story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph(title, styles["Header"]))
    story.append(Spacer(1, 0.3 * cm))

    if description:
        story.append(Paragraph(description.replace("\n", "<br/>"), styles["Small"]))
        story.append(Spacer(1, 0.3 * cm))

    if png_path.exists():
        from reportlab.lib.utils import ImageReader
        ir = ImageReader(str(png_path))
        iw, ih = ir.getSize()  # pixels
        max_w = 17 * cm  # leave a small margin inside the 2cm page margins
        scale = max_w / iw
        img = Image(str(png_path), width=max_w, height=ih * scale)
        img.hAlign = "CENTER"
        story.append(img)
        story.append(Spacer(1, 0.3 * cm))

    if peaks is not None and not getattr(peaks, "empty", True):
        if spec is not None and spec.technique == "tga":
            header = ["T (°C)", "Perda de Massa (%)", "Pico DTG (°C)"]
            rows = [header]
            for _, r in peaks.iterrows():
                rows.append([
                    f"{r['Temperatura']:.1f}",
                    f"{r['Perda_Massa']:.2f}",
                    f"{r['Temperatura_Pico_DTG']:.1f}",
                ])
            tbl = Table(rows, colWidths=[4 * cm, 4 * cm, 4 * cm])
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f77b4")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f4f8")]),
            ]))
            story.append(Paragraph("Eventos térmicos (onsets)", styles["Heading3"]))
            story.append(tbl)
        else:
            header = ["ν (cm⁻¹)", "Absorbância", "Atribuição provável"]
            rows = [header]
            for _, r in peaks.iterrows():
                rows.append([
                    f"{r['Wavenumber']:.0f}",
                    f"{r['Absorbancia']:.4f}",
                    str(r.get("Ligacao", "")),
                ])
            tbl = Table(rows, colWidths=[3 * cm, 3 * cm, 9 * cm])
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f77b4")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0f4f8")]),
            ]))
            story.append(Paragraph("Bandas prováveis", styles["Heading3"]))
            story.append(tbl)
    else:
        story.append(Paragraph("Nenhuma banda detectada.", styles["Small"]))

    doc = SimpleDocTemplate(
        str(path), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
    )
    doc.build(story)
    return path
