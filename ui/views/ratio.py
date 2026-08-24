"""Ratio / metrics view (aba Razão entre Janelas)."""

from __future__ import annotations

import streamlit as st

import espectrolab as el


def render(be, technique: str, nome: str, tema_escuro: bool) -> None:
    """Render the ratio/metrics tab. Window ratio works for any technique;
    named FTIR ratios remain a technique-specific shortcut."""
    st.subheader("📐 Razão entre Janelas Espectrais")
    s_cmp = st.session_state.get("spec_proc")
    if s_cmp is None:
        st.info("Carregue e processe um espectro na aba Análise Individual primeiro.")
        return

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

    if be.key == "tga":
        # TGA plots temperature ascending; onsets are reported in the table.
        fig_r = el.viz.tga_figure(
            s_cmp, onsets=st.session_state.get("peaks"),
            title=nome, dark=tema_escuro, backend=be)
    else:
        fig_r = el.viz.signal_figure(
            s_cmp, peaks=st.session_state.get("peaks"),
            title=nome, dark=tema_escuro, backend=be)
    fig_r.add_vrect(x0=nlo, x1=nhi, fillcolor="rgba(31,119,195,0.15)",
                    line_width=0, annotation_text="num", annotation_position="top left")
    fig_r.add_vrect(x0=dlo, x1=dhi, fillcolor="rgba(255,127,14,0.15)",
                    line_width=0, annotation_text="den", annotation_position="top right")
    st.plotly_chart(fig_r, use_container_width=True, key="plot_aba4_ratio")
