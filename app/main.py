"""
TRUST-X Main Application Entry Point
Multi-page Streamlit application for benchmarking and auditing trustworthy NLP
in Dravidian and Indo-Aryan code-mixed social media text.
"""

from pathlib import Path
import sys

import streamlit as st

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    import shap  # noqa: F401
except ModuleNotFoundError:
    st.set_page_config(page_title="TRUST-X", page_icon=":material/shield:", layout="wide")
    st.error("TRUST-X is missing one or more runtime dependencies.")
    st.info("Install the project requirements before launching the app:")
    st.code("python -m pip install -r requirements.txt")
    st.caption("If the environment is CPU-only, install PyTorch CPU wheels first:")
    st.code("python -m pip install --index-url https://download.pytorch.org/whl/cpu torch")
    st.stop()

# Ensure project root is in sys.path
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="TRUST-X · Trustworthy Code-Mixed NLP",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Overview": [
        st.Page(
            "pages/01_dashboard.py",
            title="Dashboard",
            icon=":material/dashboard:",
            default=True,
        ),
    ],
    "Interactive Inference": [
        st.Page(
            "pages/02_live_detection.py",
            title="Live Detection",
            icon=":material/search:",
        ),
    ],
    "Model Auditing": [
        st.Page(
            "pages/03_model_evaluation.py",
            title="Model Evaluation",
            icon=":material/analytics:",
        ),
        st.Page(
            "pages/04_model_comparison.py",
            title="Model Comparison",
            icon=":material/balance:",
        ),
        st.Page(
            "pages/05_twi_sensitivity.py",
            title="TWI Sensitivity",
            icon=":material/science:",
        ),
    ],
}

with st.sidebar:
    st.markdown("## :material/shield: TRUST-X")
    st.caption("Trustworthiness Evaluation for Indian Code-Mixed NLP")
    st.space("small")
    with st.container(border=True):
        st.markdown("**Evaluation Pillars**")
        st.caption(
            "• Performance (Macro-F1)\n"
            "• Explainability (SHAP)\n"
            "• Robustness (Noise Resilience)\n"
            "• Calibration (ECE & Brier)"
        )
    st.caption("Phase 1 Frozen Benchmark · v1.1")

pg = st.navigation(pages)
pg.run()
