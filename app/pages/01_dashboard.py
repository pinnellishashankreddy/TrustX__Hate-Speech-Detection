"""
TRUST-X Application: Page 01 - Dashboard
High-level project orientation, mathematical framework, 4-pillar overview, and frozen experiment leaderboard.
"""

import streamlit as st

from app.data_loader import load_model_averages_df, load_experiments_df
from app.config import PILLARS


st.title(":material/shield: TRUST-X: Trustworthy code-mixed NLP")
st.caption(
    "Benchmarking performance, explainability, robustness, and calibration "
    "across 12 empirical experiments in Indian code-mixed social media text."
)

# Top KPI Row
with st.container(horizontal=True):
    st.metric("Experiments", "12", "Frozen & canonical", border=True)
    st.metric("Languages", "4", "Hindi · Telugu · Tamil · Malayalam", border=True)
    st.metric("Architectures", "3", "mBERT · IndicBERT · XLM-R", border=True)
    st.metric("Trust pillars", "4", "25% default weight each", border=True)

st.space("small")

# Section 1: Four Pillars
st.subheader(":material/account_balance: The four pillars of trustworthiness")
st.caption(
    "In high-stakes moderation of code-mixed text, models must be accurate, "
    "well-calibrated, resilient to noisy spellings, and faithful in token-level explanations."
)

pillar_icons = {
    "Performance": ":material/speed:",
    "Explainability": ":material/psychology:",
    "Robustness": ":material/security:",
    "Calibration": ":material/tune:",
}

cols = st.columns(4)
for col, (name, meta) in zip(cols, PILLARS.items()):
    with col:
        with st.container(border=True, height="stretch"):
            st.markdown(f"**{pillar_icons.get(name, '')} {name}**")
            st.badge(meta["metric"], color="green")
            st.caption(meta["description"])
            st.caption("Default weight: **25%**")

with st.expander("Trustworthiness Index (TWI) mathematical formulation", icon=":material/functions:"):
    st.latex(
        r"\text{TWI} = w_{\text{perf}} \cdot \mathcal{S}_{\text{perf}} + "
        r"w_{\text{expl}} \cdot \mathcal{S}_{\text{expl}} + "
        r"w_{\text{rob}} \cdot \mathcal{S}_{\text{rob}} + "
        r"w_{\text{calib}} \cdot \mathcal{S}_{\text{calib}}"
    )
    st.markdown(
        r"""
        - $\mathcal{S}_{\text{perf}} = \text{Macro-F1}$ (class-balanced predictive score)
        - $\mathcal{S}_{\text{expl}} = \text{Compactness}$ (SHAP attribution mass on salient tokens)
        - $\mathcal{S}_{\text{rob}} = 0.6 \cdot \text{F1-Retention} + 0.4 \cdot (1 - \text{Flip-Rate})$
        - $\mathcal{S}_{\text{calib}} = 0.5 \cdot (1 - \text{ECE}) + 0.5 \cdot \max(0, 1 - 2 \cdot \text{Brier})$
        - Balanced profile: $w_{\text{perf}} = w_{\text{expl}} = w_{\text{rob}} = w_{\text{calib}} = 0.25$
        """
    )

st.space("small")

# Section 2: Cross-Language Model Averages
st.subheader(":material/leaderboard: Cross-language model averages")
with st.container(border=True):
    try:
        model_avg_df = load_model_averages_df().copy()
        st.dataframe(
            model_avg_df,
            hide_index=True,
            column_config={
                "model": st.column_config.TextColumn("Architecture"),
                "test_accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                "test_macro_f1": st.column_config.NumberColumn("Macro-F1", format="%.4f"),
                "ece": st.column_config.NumberColumn("ECE ↓", format="%.4f"),
                "brier": st.column_config.NumberColumn("Brier ↓", format="%.4f"),
                "robustness_score": st.column_config.NumberColumn("Robustness ↑", format="%.4f"),
                "explainability_score": st.column_config.NumberColumn("Explainability ↑", format="%.4f"),
                "twi": st.column_config.ProgressColumn(
                    "Balanced TWI ↑", min_value=0.0, max_value=1.0, format="%.4f"
                ),
            },
        )
    except Exception as e:
        st.error(f"Error loading model averages: {e}")

st.space("small")

# Section 3: Canonical Experiments Leaderboard
st.subheader(":material/emoji_events: Canonical experiments leaderboard")
with st.container(border=True):
    try:
        exp_df = load_experiments_df().copy().sort_values(by="twi", ascending=False)
        keep_cols = [
            "experiment_id",
            "language",
            "model",
            "test_macro_f1",
            "twi",
            "test_accuracy",
            "ece",
            "robustness_score",
            "explainability_score",
        ]
        lb_df = exp_df[[c for c in keep_cols if c in exp_df.columns]].copy()
        st.dataframe(
            lb_df,
            hide_index=True,
            column_config={
                "experiment_id": st.column_config.TextColumn("Experiment ID"),
                "language": st.column_config.TextColumn("Language"),
                "model": st.column_config.TextColumn("Model"),
                "test_macro_f1": st.column_config.NumberColumn("Macro-F1", format="%.4f"),
                "twi": st.column_config.ProgressColumn(
                    "Balanced TWI", min_value=0.0, max_value=1.0, format="%.4f"
                ),
                "test_accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                "ece": st.column_config.NumberColumn("ECE", format="%.4f"),
                "robustness_score": st.column_config.NumberColumn("Robustness", format="%.4f"),
                "explainability_score": st.column_config.NumberColumn("Explainability", format="%.4f"),
            },
        )
    except Exception as e:
        st.error(f"Error loading experiments leaderboard: {e}")

st.caption(
    "Scientific integrity note: Evaluation pages report frozen test-split metrics across all 12 experiments. "
    "Live Detection produces qualitative single-sample predictions and SHAP attributions only."
)
