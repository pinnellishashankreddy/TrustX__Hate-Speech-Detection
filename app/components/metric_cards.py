"""
TRUST-X Metric Cards Component
Renders clean, bordered metric cards for experimental evaluation.
"""

from typing import Dict, Any, Optional
import streamlit as st


def render_experiment_metric_cards(record: Dict[str, Any], title: Optional[str] = None):
    """
    Renders 2 rows of bordered metric cards for a given frozen experiment record.
    Row 1: Standard predictive & calibration metrics (Accuracy, Macro-F1, ECE, Brier)
    Row 2: Normalized Trustworthiness Pillars & Balanced TWI
    """
    if title:
        st.subheader(title)

    acc = float(record.get("test_accuracy", 0.0))
    f1 = float(record.get("test_macro_f1", 0.0))
    ece = float(record.get("ece", 0.0))
    brier = float(record.get("brier", 0.0))
    rob = float(record.get("robustness_score", 0.0))
    expl = float(record.get("explainability_score", 0.0))
    calib = float(record.get("calibration_score", 0.0))
    twi = float(record.get("twi", 0.0))

    st.markdown("##### :material/monitoring: Standard evaluation metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        label="Test accuracy",
        value=f"{acc:.4f}",
        border=True,
        help="Overall classification accuracy on the test set (higher is better).",
    )
    c2.metric(
        label="Test Macro-F1",
        value=f"{f1:.4f}",
        border=True,
        help="Unweighted mean of class F1 scores, critical for class imbalance (higher is better).",
    )
    c3.metric(
        label="ECE (lower is better)",
        value=f"{ece:.4f}",
        border=True,
        help="Expected Calibration Error between predicted confidence and empirical accuracy.",
    )
    c4.metric(
        label="Brier score (lower is better)",
        value=f"{brier:.4f}",
        border=True,
        help="Mean squared error of predicted probabilities.",
    )

    st.space("small")
    st.markdown("##### :material/shield: Trust pillars & composite TWI")
    c5, c6, c7, c8 = st.columns(4)
    c5.metric(
        label="Robustness score",
        value=f"{rob:.4f}",
        border=True,
        help="Stability under character and word-level perturbations (higher is better).",
    )
    c6.metric(
        label="Explainability score",
        value=f"{expl:.4f}",
        border=True,
        help="SHAP attribution compactness on salient tokens (higher is better).",
    )
    c7.metric(
        label="Calibration score",
        value=f"{calib:.4f}",
        border=True,
        help="Composite calibration score normalized to [0, 1] from ECE and Brier.",
    )
    c8.metric(
        label="Balanced TWI",
        value=f"{twi:.4f}",
        delta=f"{twi - f1:+.4f} vs F1",
        border=True,
        help="Trustworthiness Index with equal 0.25 weights across all 4 pillars.",
    )
