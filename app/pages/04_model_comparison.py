"""
TRUST-X Application: Page 04 - Model Comparison
Cross-model comparative analysis per language and embedded publication-ready figures.
"""

import streamlit as st

from app.config import (
    FIG_ACC_VS_F1,
    FIG_F1_VS_TWI,
    FIG_MACRO_F1,
    FIG_PILLARS,
    FIG_TWI,
    LANGUAGE_DISPLAY,
    LANGUAGE_REVERSE,
    LANGUAGES,
)
from app.data_loader import get_language_comparison_df, load_model_averages_df


st.title(":material/balance: Model comparison")
st.caption("Side-by-side comparative analysis of mBERT, IndicBERT, and XLM-RoBERTa across all metrics.")

lang_opts = [LANGUAGE_DISPLAY[l] for l in LANGUAGES]
selected_lang_display = st.segmented_control(
    "Select language for direct comparison",
    options=lang_opts,
    default=lang_opts[0],
    key="cmp_lang_ctrl",
) or lang_opts[0]
selected_lang = LANGUAGE_REVERSE[selected_lang_display]

st.subheader(f":material/compare: 3-Model comparison: {selected_lang_display}")
with st.container(border=True):
    comp_df = get_language_comparison_df(selected_lang)
    if not comp_df.empty:
        keep = [
            "model",
            "test_accuracy",
            "test_macro_f1",
            "ece",
            "brier",
            "robustness_score",
            "explainability_score",
            "calibration_score",
            "twi",
        ]
        display_df = comp_df[[c for c in keep if c in comp_df.columns]].copy()
        st.dataframe(
            display_df,
            hide_index=True,
            column_config={
                "model": st.column_config.TextColumn("Model"),
                "test_accuracy": st.column_config.NumberColumn("Accuracy ↑", format="%.4f"),
                "test_macro_f1": st.column_config.NumberColumn("Macro-F1 ↑", format="%.4f"),
                "ece": st.column_config.NumberColumn("ECE ↓", format="%.4f"),
                "brier": st.column_config.NumberColumn("Brier ↓", format="%.4f"),
                "robustness_score": st.column_config.NumberColumn("Robustness ↑", format="%.4f"),
                "explainability_score": st.column_config.NumberColumn("Explainability ↑", format="%.4f"),
                "calibration_score": st.column_config.NumberColumn("Calibration ↑", format="%.4f"),
                "twi": st.column_config.ProgressColumn(
                    "Balanced TWI ↑", min_value=0.0, max_value=1.0, format="%.4f"
                ),
            },
        )
    else:
        st.warning(f"No comparative data available for {selected_lang_display}.")

st.space("small")
st.subheader(":material/image: Publication-quality comparative figures")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Macro-F1 comparison",
    "TWI comparison",
    "Trust pillars",
    "Accuracy vs Macro-F1",
    "Macro-F1 vs TWI",
])

figures = [
    (tab1, FIG_MACRO_F1, "Figure 1: Test Macro-F1 comparison across 4 languages and 3 models."),
    (tab2, FIG_TWI, "Figure 2: Trustworthiness Index (Balanced TWI) across 4 languages and 3 models."),
    (tab3, FIG_PILLARS, "Figure 3: Multi-dimensional breakdown of all 4 Trust Pillars per language and model."),
    (tab4, FIG_ACC_VS_F1, "Figure 4: Test Accuracy vs Test Macro-F1 with non-overlapping annotations."),
    (tab5, FIG_F1_VS_TWI, "Figure 5: Macro-F1 vs TWI scatter illustrating the divergence between raw F1 and holistic trust."),
]

for tab, fig_path, caption in figures:
    with tab:
        if fig_path.exists():
            st.image(str(fig_path), caption=caption, width="stretch")
        else:
            st.error(f"Figure not found: {fig_path}")

st.space("small")
st.subheader(":material/public: Global model averages across all 4 languages")
with st.container(border=True):
    try:
        avg_df = load_model_averages_df().copy()
        st.dataframe(
            avg_df,
            hide_index=True,
            column_config={
                "model": st.column_config.TextColumn("Architecture"),
                "test_accuracy": st.column_config.NumberColumn("Mean accuracy", format="%.4f"),
                "test_macro_f1": st.column_config.NumberColumn("Mean Macro-F1", format="%.4f"),
                "ece": st.column_config.NumberColumn("Mean ECE", format="%.4f"),
                "brier": st.column_config.NumberColumn("Mean Brier", format="%.4f"),
                "robustness_score": st.column_config.NumberColumn("Mean robustness", format="%.4f"),
                "explainability_score": st.column_config.NumberColumn("Mean explainability", format="%.4f"),
                "twi": st.column_config.ProgressColumn(
                    "Mean Balanced TWI", min_value=0.0, max_value=1.0, format="%.4f"
                ),
            },
        )
    except Exception as e:
        st.error(f"Error loading model averages: {e}")
