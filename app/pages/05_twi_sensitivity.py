"""
TRUST-X Application: Page 05 - TWI Sensitivity
Sensitivity analysis across diverse pillar weighting profiles.
"""

import streamlit as st

from app.config import FIG_SENSITIVITY
from app.data_loader import load_twi_sensitivity_df, load_twi_sensitivity_model_df


st.title(":material/science: TWI sensitivity analysis")
st.caption(
    "Evaluating ranking stability of the Trustworthiness Index across four operational pillar weighting profiles."
)

profiles = [
    ("1. Balanced (Default)", "Equal importance across all trust dimensions.", "Perf 25% · Expl 25% · Rob 25% · Calib 25%", "green"),
    ("2. Performance-heavy", "Emphasizes raw classification performance.", "Perf 50% · Expl 15% · Rob 20% · Calib 15%", "blue"),
    ("3. Robustness-heavy", "Prioritizes resilience to noisy inputs.", "Perf 20% · Expl 15% · Rob 45% · Calib 20%", "orange"),
    ("4. Calibration-heavy", "Prioritizes reliability of confidence scores.", "Perf 20% · Expl 15% · Rob 20% · Calib 45%", "violet"),
]

st.subheader(":material/tune: Operational weight profiles")
cols = st.columns(4)
for col, (title, desc, split, color) in zip(cols, profiles):
    with col:
        with st.container(border=True, height="stretch"):
            st.markdown(f"**{title}**")
            st.caption(desc)
            st.badge(split, color=color)

st.space("small")
st.subheader(":material/show_chart: Sensitivity visualization")
with st.container(border=True):
    if FIG_SENSITIVITY.exists():
        st.image(
            str(FIG_SENSITIVITY),
            caption="Figure 6: TWI across the four operational weight profiles.",
            width="stretch",
        )
    else:
        st.error(f"Figure not found at: {FIG_SENSITIVITY}")

st.space("small")
st.subheader(":material/table_chart: Cross-language model averages by profile")
with st.container(border=True):
    try:
        sens_model_df = load_twi_sensitivity_model_df().copy()
        st.dataframe(
            sens_model_df,
            hide_index=True,
            column_config={
                "model": st.column_config.TextColumn("Model"),
                "balanced_twi": st.column_config.NumberColumn("Balanced (25/25/25/25)", format="%.4f"),
                "performance_heavy_twi": st.column_config.NumberColumn("Perf-heavy (50/15/20/15)", format="%.4f"),
                "robustness_heavy_twi": st.column_config.NumberColumn("Rob-heavy (20/15/45/20)", format="%.4f"),
                "calibration_heavy_twi": st.column_config.NumberColumn("Calib-heavy (20/15/20/45)", format="%.4f"),
            },
        )
    except Exception as e:
        st.error(f"Error loading sensitivity model averages: {e}")

st.space("small")
st.subheader(":material/list_alt: Complete 12-experiment sensitivity breakdown")
with st.container(border=True):
    try:
        sens_df = load_twi_sensitivity_df().copy()
        st.dataframe(
            sens_df,
            hide_index=True,
            column_config={
                "experiment_id": st.column_config.TextColumn("Experiment ID"),
                "language": st.column_config.TextColumn("Language"),
                "model": st.column_config.TextColumn("Model"),
                "balanced_twi": st.column_config.NumberColumn("Balanced", format="%.4f"),
                "performance_heavy_twi": st.column_config.NumberColumn("Perf-heavy", format="%.4f"),
                "robustness_heavy_twi": st.column_config.NumberColumn("Rob-heavy", format="%.4f"),
                "calibration_heavy_twi": st.column_config.NumberColumn("Calib-heavy", format="%.4f"),
            },
        )
    except Exception as e:
        st.error(f"Error loading experiment sensitivity table: {e}")

st.success(
    "Key takeaway: The model ranking **XLM-RoBERTa > mBERT > IndicBERT** remains strictly invariant "
    "across all four weighting schemes (Spearman rank correlation > 0.93).",
    icon=":material/check_circle:",
)
