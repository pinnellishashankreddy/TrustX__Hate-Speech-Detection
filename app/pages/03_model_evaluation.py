"""
TRUST-X Application: Page 03 - Model Evaluation
Inspect frozen evaluation metrics, calibration, and trust pillar breakdown for any of the 12 experiments.
"""

import streamlit as st

from app.components.metric_cards import render_experiment_metric_cards
from app.components.trust_pillar_gauge import render_trust_pillars_breakdown
from app.config import (
    LANGUAGE_DISPLAY,
    LANGUAGE_REVERSE,
    LANGUAGES,
    MODEL_DISPLAY,
    MODEL_REVERSE,
    MODEL_SHORT_DISPLAY,
    MODELS,
)
from app.data_loader import get_experiment_record


st.title(":material/analytics: Model evaluation")
st.caption("Deep-dive inspection of frozen test metrics across the four trustworthiness pillars.")

col_lang, col_model = st.columns(2)
with col_lang:
    lang_opts = [LANGUAGE_DISPLAY[l] for l in LANGUAGES]
    selected_lang_display = st.segmented_control(
        "Language",
        options=lang_opts,
        default=lang_opts[0],
        key="eval_lang_ctrl",
    ) or lang_opts[0]
    selected_lang = LANGUAGE_REVERSE[selected_lang_display]

with col_model:
    model_opts = [MODEL_SHORT_DISPLAY[m] for m in MODELS]
    selected_model_display = st.segmented_control(
        "Architecture",
        options=model_opts,
        default=model_opts[2],
        key="eval_model_ctrl",
    ) or model_opts[2]
    selected_model = MODEL_REVERSE[selected_model_display]

record = get_experiment_record(selected_lang, selected_model)
if record is None:
    st.error(f"No experimental data found for {selected_lang_display} - {selected_model_display}.")
    st.stop()

exp_id = record.get("experiment_id", f"{selected_lang}_{selected_model}")
status = record.get("status", "COMPLETED")

with st.container(border=True):
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.markdown(
            f"**Experiment:** `{exp_id}` · **Language:** {selected_lang_display} · "
            f"**Model:** {MODEL_DISPLAY[selected_model]}"
        )
        st.badge(f"{status} (Frozen)", icon=":material/lock:", color="green")

render_experiment_metric_cards(record)
st.space("small")
render_trust_pillars_breakdown(record)
st.space("small")

with st.container(border=True):
    st.markdown("##### :material/insights: Pillar analysis")
    f1 = float(record.get("test_macro_f1", 0.0))
    twi = float(record.get("twi", 0.0))
    ece = float(record.get("ece", 0.0))
    rob = float(record.get("robustness_score", 0.0))
    gap = twi - f1

    st.markdown(
        f"""
        - **Performance vs trustworthiness:** Macro-F1 of **{f1:.4f}** vs Balanced TWI of **{twi:.4f}** (gap `{gap:+.4f}`).
        - **Calibration audit:** ECE is `{ece:.4f}` — {"strong probability calibration." if ece < 0.15 else "elevated confidence error; probability scaling recommended."}
        - **Adversarial resilience:** Robustness score is `{rob:.4f}` across character and word-level perturbations.
        """
    )
