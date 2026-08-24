"""Export helpers (PNG / PDF) shared by the app views."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import streamlit as st

import espectrolab as el


def export_png_button(fig_mpl, file_name: str) -> None:
    """Render a 'download PNG' button for a matplotlib figure."""
    try:
        import matplotlib.pyplot as plt

        buf = io.BytesIO()
        fig_mpl.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig_mpl)
        st.download_button(
            "⬇️ Figura (PNG)",
            data=buf.getvalue(),
            file_name=file_name,
            mime="image/png",
        )
    except Exception as e:  # noqa: BLE001
        st.warning(f"PNG indisponível (instale matplotlib): {e}")


def export_pdf_button(*, spec, peaks, title: str, description: str,
                       fig=None, file_name: str, logo_file=None,
                       metadata: dict | None = None,
                       dark: bool = False) -> None:
    """Render a 'generate + download PDF' button (laudo structure)."""
    if st.button("📝 Gerar Relatório (Laudo)", key=f"pdf_{file_name}"):
        try:
            tmp = tempfile.mkdtemp()
            logo_path = None
            if logo_file is not None:
                logo_path = Path(tmp) / "logo.png"
                logo_path.write_bytes(logo_file.getbuffer())
            pdf_path = Path(tmp) / file_name
            el.generate_pdf(
                pdf_path, spec=spec, peaks=peaks, title=title,
                description=description, logo_path=logo_path,
                fig=fig, dark=dark, metadata=metadata,
            )
            st.download_button(
                "⬇️ Baixar Relatório PDF",
                data=pdf_path.read_bytes(),
                file_name=file_name,
                mime="application/pdf",
            )
            st.success("Relatório (laudo) gerado.")
        except Exception as e:  # noqa: BLE001
            st.error(f"Falha ao gerar PDF: {e}")
