"""
TRUST-X SHAP Token Attribution Display Component
Renders token-level attributions with clean, high-contrast color coding.
"""

from typing import List, Optional
import html
import streamlit as st


def render_token_attributions(
    tokens: List[str],
    attributions: List[float],
    predicted_label: Optional[str] = None,
    confidence: Optional[float] = None,
):
    """
    Renders token attribution highlights as colored pill spans.
    Positive attributions (pushing toward Harmful) use crimson tints;
    Negative attributions (pushing toward Non-Harmful) use teal/cobalt tints.
    """
    if not tokens or not attributions or len(tokens) != len(attributions):
        st.info("No token attribution data available to display.")
        return

    max_abs = max(abs(a) for a in attributions) if attributions else 1.0
    if max_abs == 0:
        max_abs = 1.0

    html_spans = []
    for token, attr in zip(tokens, attributions):
        norm_score = attr / max_abs
        safe_token = html.escape(token)
        if not safe_token.strip():
            continue

        if norm_score > 0:
            alpha = min(abs(norm_score) * 0.55 + 0.12, 0.68)
            bg_color = f"rgba(220, 38, 38, {alpha:.2f})"
            border = "1px solid rgba(220, 38, 38, 0.35)"
            color = "#7F1D1D"
        elif norm_score < 0:
            alpha = min(abs(norm_score) * 0.55 + 0.12, 0.68)
            bg_color = f"rgba(15, 118, 110, {alpha:.2f})"
            border = "1px solid rgba(15, 118, 110, 0.35)"
            color = "#134E4A"
        else:
            bg_color = "#F1F5F9"
            border = "1px solid #CBD5E1"
            color = "#334155"

        span = (
            f'<span style="background-color:{bg_color};color:{color};border:{border};'
            f'padding:3px 7px;margin:3px;border-radius:6px;display:inline-block;'
            f'font-family:\'JetBrains Mono\',monospace;font-size:0.88em;font-weight:500;" '
            f'title="SHAP attribution: {attr:+.4f}">{safe_token}</span>'
        )
        html_spans.append(span)

    container_html = (
        '<div style="padding:14px;border:1px solid #CBD5E1;border-radius:10px;'
        'background:#FFFFFF;line-height:2.1;">'
        + " ".join(html_spans)
        + "</div>"
        '<div style="margin-top:8px;font-size:0.82em;color:#475569;display:flex;justify-content:space-between;">'
        '<span><span style="color:#0F766E;font-weight:600;">&#9632; Teal:</span> Pushes toward Safe</span>'
        '<span><span style="color:#DC2626;font-weight:600;">&#9632; Crimson:</span> Pushes toward Harmful</span>'
        "</div>"
    )
    st.html(container_html)
