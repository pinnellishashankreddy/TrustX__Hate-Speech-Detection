"""
TRUST-X Trust Pillar Gauge Component
Visualizes the 4 normalized trust pillars and their contributions to TWI.
"""

from typing import Dict, Any
import pandas as pd
import streamlit as st


def render_trust_pillars_breakdown(record: Dict[str, Any]):
    """Renders the 4 normalized TRUST-X pillars alongside their balanced TWI weights."""
    st.markdown("##### :material/bar_chart: Trust pillars breakdown")

    perf = float(record.get("test_macro_f1", 0.0))
    expl = float(record.get("explainability_score", 0.0))
    rob = float(record.get("robustness_score", 0.0))
    calib = float(record.get("calibration_score", 0.0))
    twi = float(record.get("twi", 0.0))

    col_chart, col_details = st.columns([3, 2])

    with col_chart:
        with st.container(border=True, height="stretch"):
            pillars_df = pd.DataFrame({
                "Pillar": ["1. Performance", "2. Explainability", "3. Robustness", "4. Calibration"],
                "Score": [perf, expl, rob, calib],
            })
            st.bar_chart(
                pillars_df,
                x="Pillar",
                y="Score",
                horizontal=True,
                color="#0F766E",
            )
            st.caption("All 4 pillars normalized to [0, 1] (higher = more trustworthy).")

    with col_details:
        with st.container(border=True, height="stretch"):
            st.markdown("**Balanced TWI contributions (0.25 weight each)**")
            contrib_df = pd.DataFrame({
                "Pillar": ["Performance", "Explainability", "Robustness", "Calibration"],
                "Raw Score": [perf, expl, rob, calib],
                "Weighted (×0.25)": [0.25 * perf, 0.25 * expl, 0.25 * rob, 0.25 * calib],
            })
            st.dataframe(
                contrib_df,
                hide_index=True,
                column_config={
                    "Raw Score": st.column_config.ProgressColumn(
                        "Score", min_value=0.0, max_value=1.0, format="%.4f"
                    ),
                    "Weighted (×0.25)": st.column_config.NumberColumn(
                        "TWI Share", format="%.4f"
                    ),
                },
            )
            st.metric("Composite Balanced TWI", f"{twi:.4f}")
