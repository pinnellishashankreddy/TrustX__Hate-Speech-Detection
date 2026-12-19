"""
TRUST-X Application: Page 02 - Live Detection & Comparative Explainability
3-Model parallel inference interface: mBERT | IndicBERT | XLM-R
Displays predictions, probabilities, model agreement, and side-by-side SHAP attributions.
"""

import html as html_lib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch

from app.components.shap_display import render_token_attributions
from app.config import (
    LANGUAGE_DISPLAY,
    LANGUAGE_REVERSE,
    LANGUAGES,
    SAMPLE_TEXTS,
    TASK_LABEL_MAPPINGS,
    get_label_semantics,
)
from app.model_loader import check_checkpoint_exists, load_model_and_tokenizer
from src.data.preprocessing import clean_text

_MODEL_KEYS = ["mbert", "indicbert", "xlmr"]
_MODEL_LABELS = {
    "mbert": "mBERT",
    "indicbert": "IndicBERT",
    "xlmr": "XLM-R",
}
_SHAP_MAX_EVALS = 30


def _run_inference(model, tokenizer, device, cleaned_text: str):
    """Run tokenization + forward pass; return (prob_0, prob_1, pred_class, confidence)."""
    enc = tokenizer(
        cleaned_text,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    prob_0 = float(probs[0])
    prob_1 = float(probs[1])
    pred_class = int(np.argmax(probs))
    confidence = float(np.max(probs))
    return prob_0, prob_1, pred_class, confidence


def _run_shap(model, tokenizer, device, cleaned_text: str, target_class: int):
    """Compute SHAP token attributions for `target_class`."""
    def _predict_fn(texts):
        if isinstance(texts, str):
            texts = [texts]
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            )
            return torch.softmax(out.logits, dim=-1).cpu().numpy()

    masker = shap.maskers.Text(tokenizer)
    explainer = shap.Explainer(_predict_fn, masker)
    shap_res = explainer([cleaned_text], max_evals=_SHAP_MAX_EVALS)
    tokens = list(shap_res[0].data)
    attributions = shap_res[0].values[:, target_class].tolist()
    return tokens, attributions


def _on_language_change():
    """Sync sample text when switching target language."""
    lang_display = st.session_state.get("live_lang_select", "Hindi")
    lang_key = LANGUAGE_REVERSE.get(lang_display, "hindi")
    st.session_state["live_text_area"] = SAMPLE_TEXTS.get(lang_key, "")


def _load_sample_text(lang_key: str):
    """Populate the text area with the sample sentence for the active language."""
    st.session_state["live_text_area"] = SAMPLE_TEXTS.get(lang_key, "")


# ── Page Header ───────────────────────────────────────────────────────────────
st.title(":material/search: Live detection & explainability")
st.caption(
    "Analyze any code-mixed social media text simultaneously across "
    "mBERT, IndicBERT, and XLM-RoBERTa."
)

# ── Language Selector & Model Status ──────────────────────────────────────────
lang_options = [LANGUAGE_DISPLAY[l] for l in LANGUAGES]
selected_lang_display = st.segmented_control(
    "Target language",
    options=lang_options,
    default=lang_options[0],
    key="live_lang_select",
    on_change=_on_language_change,
)
if not selected_lang_display:
    selected_lang_display = lang_options[0]
selected_lang = LANGUAGE_REVERSE[selected_lang_display]

if "live_text_area" not in st.session_state:
    st.session_state["live_text_area"] = SAMPLE_TEXTS.get(selected_lang, "")

task_info = TASK_LABEL_MAPPINGS.get(selected_lang, {})
task_name = task_info.get("task_name", "Classification")

ckpt_cols = st.columns(3)
for col, mk in zip(ckpt_cols, _MODEL_KEYS):
    has_ckpt, _, sp = check_checkpoint_exists(selected_lang, mk)
    with col:
        with st.container(border=True):
            st.markdown(f"**{_MODEL_LABELS[mk]}**")
            if has_ckpt:
                st.badge("Fine-tuned checkpoint", icon=":material/verified:", color="green")
            else:
                st.badge("Pretrained base fallback", icon=":material/info:", color="orange")

st.caption(
    f"Task: **{task_name}** · "
    f"Class 0 = `{task_info.get(0, {}).get('name')}` · "
    f"Class 1 = `{task_info.get(1, {}).get('name')}`"
)

# ── Input Composer Card ───────────────────────────────────────────────────────
with st.container(border=True):
    user_input = st.text_area(
        "Social media comment or post (Latin / native script / code-mixed)",
        height=100,
        placeholder="Type or paste a code-mixed sentence here...",
        key="live_text_area",
    )

    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        compute_shap = st.toggle(
            "Compute SHAP token attributions (~15–45 s per model on CPU)",
            value=False,
            help=(
                "Calculates Shapley values using a partition text masker for all three models "
                "to highlight tokens pushing toward or against the harmful class."
            ),
        )
        with st.container(horizontal=True):
            st.button(
                "Load sample",
                icon=":material/auto_fix_high:",
                on_click=_load_sample_text,
                args=(selected_lang,),
            )
            analyze_clicked = st.button(
                "Analyze with all models",
                type="primary",
                icon=":material/play_arrow:",
            )

st.caption(
    "Scientific boundary: Live predictions are qualitative outputs on user-supplied text. "
    "Dataset-level metrics (Macro-F1, ECE, TWI) are never computed from single inputs."
)

if not analyze_clicked:
    st.stop()

raw_text = (user_input or "").strip()
if not raw_text:
    st.warning("Please enter non-empty text to analyze.", icon=":material/warning:")
    st.stop()

cleaned_input = clean_text(raw_text)
if not cleaned_input:
    st.warning(
        "Text contains only whitespace or invalid characters after preprocessing.",
        icon=":material/warning:",
    )
    st.stop()

# ── Step 1: Run Inference Across All 3 Architectures ──────────────────────────
st.space("small")
st.subheader(":material/hub: 3-Model comparative predictions")

results = {}
with st.spinner("Loading models and running inference for mBERT, IndicBERT, and XLM-R..."):
    for mk in _MODEL_KEYS:
        try:
            loaded = load_model_and_tokenizer(selected_lang, mk)
            prob_0, prob_1, pred_class, confidence = _run_inference(
                loaded["model"], loaded["tokenizer"], loaded["device"], cleaned_input
            )
            results[mk] = {
                "prob_0": prob_0,
                "prob_1": prob_1,
                "pred_class": pred_class,
                "confidence": confidence,
                "loaded": loaded,
                "error": None,
            }
        except Exception as e:
            results[mk] = {
                "prob_0": 0.0,
                "prob_1": 0.0,
                "pred_class": -1,
                "confidence": 0.0,
                "loaded": None,
                "error": str(e),
            }

# Display subtle fallback info if any model used an ungated mirror
fallback_notes = [
    f"**{_MODEL_LABELS[mk]}**: {results[mk]['loaded']['warning']}"
    for mk in _MODEL_KEYS
    if results[mk]["loaded"] and results[mk]["loaded"].get("warning")
]
if fallback_notes:
    with st.expander("Model checkpoint notes", icon=":material/info:"):
        for note in fallback_notes:
            st.caption(f"• {note}")

# ── Step 2: Side-by-Side Prediction Cards ─────────────────────────────────────
sem_0 = get_label_semantics(selected_lang, 0)
sem_1 = get_label_semantics(selected_lang, 1)

card_cols = st.columns(3)
for col, mk in zip(card_cols, _MODEL_KEYS):
    r = results[mk]
    with col:
        with st.container(border=True, height="stretch"):
            if r["error"]:
                st.markdown(f"**{_MODEL_LABELS[mk]}**")
                st.badge("Load error", icon=":material/error:", color="red")
                st.error(r["error"][:220])
                continue

            pred_sem = get_label_semantics(selected_lang, r["pred_class"])
            is_harmful = pred_sem.get("is_harmful", False)
            is_ft = r["loaded"].get("is_fine_tuned", False)

            with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                st.markdown(f"**{_MODEL_LABELS[mk]}**")
                if is_ft:
                    st.badge("Fine-tuned", color="green")
                else:
                    st.badge("Base fallback", color="orange")

            if is_harmful:
                st.badge(pred_sem["name"], icon=":material/gpp_maybe:", color="red")
            else:
                st.badge(pred_sem["name"], icon=":material/verified_user:", color="green")

            st.metric("Confidence", f"{r['confidence'] * 100:.1f}%")

            st.caption(f"Class 0 · {sem_0['name']}: **{r['prob_0'] * 100:.1f}%**")
            st.progress(min(max(r["prob_0"], 0.0), 1.0))

            st.caption(f"Class 1 · {sem_1['name']}: **{r['prob_1'] * 100:.1f}%**")
            st.progress(min(max(r["prob_1"], 0.0), 1.0))

# ── Step 3: Model Agreement Banner ────────────────────────────────────────────
successful = {mk: results[mk] for mk in _MODEL_KEYS if results[mk]["error"] is None}
if len(successful) >= 2:
    preds = {mk: successful[mk]["pred_class"] for mk in successful}
    harmful_class = 0 if selected_lang == "hindi" else 1
    harmful_count = sum(1 for p in preds.values() if p == harmful_class)
    harmless_count = len(preds) - harmful_count

    sem_harmful = get_label_semantics(selected_lang, harmful_class)
    sem_harmless = get_label_semantics(selected_lang, 1 - harmful_class)
    all_agree = harmful_count in (0, len(preds))

    st.space("small")
    with st.container(border=True):
        if all_agree:
            agreed_label = sem_harmful["name"] if harmful_count > 0 else sem_harmless["name"]
            if harmful_count == 0:
                st.success(
                    f"**Model consensus:** {len(preds)} of {len(preds)} models agree on **{agreed_label}**.",
                    icon=":material/check_circle:",
                )
            else:
                st.error(
                    f"**Model consensus:** {len(preds)} of {len(preds)} models agree on **{agreed_label}**.",
                    icon=":material/warning:",
                )
        else:
            dominant_label = sem_harmful["name"] if harmful_count > harmless_count else sem_harmless["name"]
            count_d = max(harmful_count, harmless_count)
            st.warning(
                f"**Split decision:** {count_d} of {len(preds)} models predict **{dominant_label}**.",
                icon=":material/balance:",
            )

# ── Step 4: Comparative Table ─────────────────────────────────────────────────
st.space("small")
st.markdown("##### :material/table_chart: Comparative summary")
summary_rows = []
for mk in _MODEL_KEYS:
    r = results[mk]
    if r["error"]:
        summary_rows.append({
            "Model": _MODEL_LABELS[mk],
            "Source": "Error",
            "Prediction": "Load error",
            f"P({sem_0['name']})": None,
            f"P({sem_1['name']})": None,
            "Confidence": None,
        })
    else:
        pred_sem = get_label_semantics(selected_lang, r["pred_class"])
        summary_rows.append({
            "Model": _MODEL_LABELS[mk],
            "Source": r["loaded"]["base_model_id"],
            "Prediction": pred_sem["name"],
            f"P({sem_0['name']})": r["prob_0"],
            f"P({sem_1['name']})": r["prob_1"],
            "Confidence": r["confidence"],
        })

summary_df = pd.DataFrame(summary_rows)
st.dataframe(
    summary_df,
    hide_index=True,
    column_config={
        f"P({sem_0['name']})": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
        f"P({sem_1['name']})": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
        "Confidence": st.column_config.NumberColumn(format="%.3f"),
    },
)

# ── Step 5: SHAP Token Attributions ───────────────────────────────────────────
if not compute_shap:
    st.caption(
        "Tip: Enable **Compute SHAP token attributions** above before clicking Analyze "
        "to inspect token-level explanations for all three architectures."
    )
    st.stop()

harmful_class_idx = 0 if selected_lang == "hindi" else 1
shap_pos_term = "Offensive" if selected_lang in ("tamil", "malayalam") else "Hateful"
shap_neg_term = "Not Offensive" if selected_lang in ("tamil", "malayalam") else "Non-Hateful"

st.space("small")
st.subheader(":material/neurology: SHAP token attribution (side-by-side)")
st.caption(
    f"Crimson highlights push toward **{shap_pos_term}**; "
    f"Teal highlights push toward **{shap_neg_term}**. "
    "SHAP values capture statistical feature associations rather than causal reasoning."
)

shap_cols = st.columns(3)
for col, mk in zip(shap_cols, _MODEL_KEYS):
    with col:
        with st.container(border=True, height="stretch"):
            st.markdown(f"**{_MODEL_LABELS[mk]}**")
            r = results[mk]
            if r["error"]:
                st.warning(f"Cannot compute SHAP: model failed to load.\n\n{r['error'][:150]}")
                continue

            pred_sem_shap = get_label_semantics(selected_lang, r["pred_class"])
            st.caption(f"Prediction: **{pred_sem_shap['name']}** ({r['confidence'] * 100:.1f}%)")

            with st.spinner(f"Computing SHAP for {_MODEL_LABELS[mk]}..."):
                try:
                    loaded = r["loaded"]
                    tokens, attributions = _run_shap(
                        model=loaded["model"],
                        tokenizer=loaded["tokenizer"],
                        device=loaded["device"],
                        cleaned_text=cleaned_input,
                        target_class=harmful_class_idx,
                    )
                    render_token_attributions(
                        tokens, attributions, pred_sem_shap["name"], r["confidence"]
                    )
                except Exception as ex:
                    st.warning(
                        f"SHAP attribution failed for **{_MODEL_LABELS[mk]}**: `{str(ex)[:250]}`. "
                        "Predictions above remain valid."
                    )
