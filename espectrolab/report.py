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
    metadata: dict | None = None,
) -> Path:
    """Build a one-page (or auto-growing) PDF *report* for an analysis.

    The layout follows a real analysis-report (laudo) structure:

        [logo]  Lab name / report title
        Identificação da amostra (name, equipment, operator, protocol, date)
        Condições do ensaio (method + technique-specific parameters)
        Gráfico da análise (rendered from ``spec``)
        Resultados (detected events / bands table)
        Observações e validação (inference disclaimer)
        Rodapé

    The figure rendering and the results table reuse the existing
    technique-aware code, so FTIR/Raman/DRX/TGA all keep their current
    quality — only the surrounding structure becomes report-like.

    Parameters
    ----------
    path : str | Path
        Output PDF path.
    spec : Spectrum
        The (preprocessed) spectrum analysed.
    peaks : pd.DataFrame
        Output of ``detect_peaks`` (or TGA onsets).
    title : str
        Report title.
    description : str
        Free-form analyst description (rendered as a paragraph).
    logo_path : str | Path | None
        Optional logo image (PNG/JPG) placed at the top.
    fig : matplotlib Figure | None
        Pre-built spectrum (or comparison) figure. If omitted, one is
        rendered from ``spec``.
    dark : bool
        Use a dark background for the rendered spectrum image.
    result : AnalysisResult | None
        Structured analysis result (overrides spec/peaks/title/description
        and adds method/parameters/derived/warnings).
    metadata : dict | None
        Report (laudo) metadata. Recognised keys (all optional):
        ``lab_name``, ``lab_address``, ``protocol``, ``sample_id``,
        ``sample_origin``, ``equipment``, ``operator``, ``date``,
        ``atmosphere`` (TGA), ``heating_rate`` (TGA, e.g. "10 K/min"),
        ``observations``. Missing keys are simply omitted.
    """
    if result is not None:
        spec = result.spec if result.spec is not None else spec
        peaks = result.peaks if result.peaks is not None else peaks
        title = result.title or title
        description = result.description or description
    from .techniques import get_backend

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

    md = metadata or {}
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=8,
                              leading=10, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name="Header", parent=styles["Title"], fontSize=16))
    styles.add(ParagraphStyle(name="Sub", parent=styles["Normal"], fontSize=9,
                              leading=11, textColor=colors.HexColor("#444444")))
    styles.add(ParagraphStyle(name="Field", parent=styles["Normal"], fontSize=8.5,
                              leading=11))
    story = []

    # ── Cabeçalho (logo + nome do lab + título) ──────────────────────────
    if logo_path is not None and Path(logo_path).exists():
        from reportlab.lib.utils import ImageReader

        raw = ImageReader(str(logo_path))
        iw, ih = raw.getSize()
        max_w, max_h = 3.0 * cm, 1.4 * cm
        scale = min(max_w / iw, max_h / ih)
        logo = Image(str(logo_path))
        logo.drawWidth = iw * scale
        logo.drawHeight = ih * scale
        logo.hAlign = "LEFT"
        header_tbl = Table(
            [[logo, Paragraph(f"<b>{md.get('lab_name', 'EspectroLab')}</b><br/>"
                              f"<font size=7>{md.get('lab_address', '')}</font>",
                              styles["Sub"])]],
            colWidths=[3.2 * cm, 11.8 * cm])
        header_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LINEBELOW", (0, 0), (-1, -1), 1, colors.HexColor("#1f77b4")),
        ]))
        story.append(header_tbl)
        story.append(Spacer(1, 0.2 * cm))

    story.append(Paragraph(title, styles["Header"]))
    story.append(Spacer(1, 0.15 * cm))

    # ── Identificação da amostra ─────────────────────────────────────────
    id_fields = [
        ("Amostra", md.get("sample_id") or title),
        ("Origem", md.get("sample_origin", "—")),
        ("Equipamento", md.get("equipment", "—")),
        ("Operador", md.get("operator", "—")),
        ("Protocolo", md.get("protocol", "—")),
        ("Data", md.get("date", "—")),
    ]
    id_rows = [[Paragraph(f"<b>{k}</b>", styles["Field"]),
                Paragraph(str(v), styles["Field"])] for k, v in id_fields]
    id_tbl = Table(id_rows, colWidths=[3.5 * cm, 13.5 * cm])
    id_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f4f8")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(Paragraph("Identificação", styles["Heading3"]))
    story.append(id_tbl)
    story.append(Spacer(1, 0.2 * cm))

    # ── Amostras comparadas ─────────────────────────────────────────────
    samples = md.get("samples")
    if samples:
        sample_lines = "<br/>".join(f"• {s}" for s in samples)
        story.append(Paragraph("Amostras comparadas", styles["Heading3"]))
        story.append(Paragraph(sample_lines, styles["Small"]))
        story.append(Spacer(1, 0.2 * cm))

    # ── Condições do ensaio ──────────────────────────────────────────────
    tech = spec.technique if spec is not None else md.get("technique")
    if tech:
        be = get_backend(tech)
        cond = [("Técnica", be.name)]
        if md.get("atmosphere"):
            cond.append(("Atmosfera", md["atmosphere"]))
        if md.get("heating_rate"):
            cond.append(("Aquecimento", md["heating_rate"]))
        cond.append(("Faixa de " + be.x_label, f"{be.x_min:g}–{be.x_max:g}"))
        cond_rows = [[Paragraph(f"<b>{k}</b>", styles["Field"]),
                      Paragraph(str(v), styles["Field"])] for k, v in cond]
        cond_tbl = Table(cond_rows, colWidths=[3.5 * cm, 13.5 * cm])
        cond_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f4f8")),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(Paragraph("Condições do ensaio", styles["Heading3"]))
        story.append(cond_tbl)
        story.append(Spacer(1, 0.2 * cm))

    # ── Descrição / parecer livre ─────────────────────────────────────────
    if description:
        story.append(Paragraph("Descrição", styles["Heading3"]))
        story.append(Paragraph(description.replace("\n", "<br/>"), styles["Small"]))
        story.append(Spacer(1, 0.2 * cm))

    # ── Gráfico ─────────────────────────────────────────────────────────
    if png_path.exists():
        from reportlab.lib.utils import ImageReader

        ir = ImageReader(str(png_path))
        iw, ih = ir.getSize()
        max_w = 17 * cm
        max_h = 22 * cm
        scale = min(max_w / iw, max_h / ih)
        img = Image(str(png_path), width=iw * scale, height=ih * scale)
        img.hAlign = "CENTER"
        story.append(img)
        story.append(Spacer(1, 0.2 * cm))

    # ── Resultados (tabela técnica reutilizada) ─────────────────────────
    story.append(_results_block(peaks, spec, styles, colors))
    story.append(Spacer(1, 0.2 * cm))

    # ── Parâmetros de processamento (reprodutibilidade) ──────────────────
    proc = md.get("processing") or {}
    raw_hash = spec.metadata.get("raw_sha256") if spec is not None else None
    if proc or raw_hash:
        rows = []
        if raw_hash:
            rows.append(("Hash SHA-256 (original)", raw_hash[:16] + "…"))
        for k, v in proc.items():
            rows.append((k, str(v)))
        if rows:
            proc_rows = [[Paragraph(f"<b>{k}</b>", styles["Field"]),
                          Paragraph(str(v), styles["Field"])] for k, v in rows]
            proc_tbl = Table(proc_rows, colWidths=[5 * cm, 12 * cm])
            proc_tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f4f8")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cccccc")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]))
            story.append(Paragraph("Parâmetros de processamento", styles["Heading3"]))
            story.append(proc_tbl)
            story.append(Spacer(1, 0.2 * cm))

    # ── Observações e validação ──────────────────────────────────────────
    if md.get("observations"):
        story.append(Paragraph("Observações", styles["Heading3"]))
        story.append(Paragraph(md["observations"].replace("\n", "<br/>"),
                               styles["Small"]))
        story.append(Spacer(1, 0.15 * cm))
    story.append(Paragraph(
        "Validação: os eventos/atribuições acima são inferência algorítmica "
        "a partir da forma da curva e dos critérios de detecção; não constituem "
        "verdade experimental. Confirmar com especialista.", styles["Small"]))

    # ── Rodapé ────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        f"Gerado por EspectroLab · {md.get('lab_name', 'EspectroLab')} · "
        f"{md.get('date', '')}", styles["Sub"]))

    doc = SimpleDocTemplate(
        str(path), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
    )
    doc.build(story)
    return path


def _results_block(peaks, spec, styles, colors):
    """Reused results table (TGA onsets or spectral bands)."""
    from reportlab.lib.units import cm
    from reportlab.platypus import KeepTogether, Paragraph, Table, TableStyle

    # Comparison reports pass peaks=None: show a note instead of an empty
    # "no bands" line, since the figure already carries the comparison.
    if peaks is None or getattr(peaks, "empty", True):
        return Paragraph(
            "Comparação visual entre amostras — consulte o gráfico acima.",
            styles["Small"])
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
        story = [Paragraph("Eventos térmicos (onsets)", styles["Heading3"]), tbl]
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
        story = [Paragraph("Bandas prováveis", styles["Heading3"]), tbl]
    return KeepTogether(story)
