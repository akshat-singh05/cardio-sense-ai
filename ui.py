"""
ui.py — Streamlit web UI for the health monitoring system.

Uses predict_full_pipeline() for all predictions.
v2.3.1: System branding, contribution disclaimer, OOD indicator,
        configurable confidence display.
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    FEATURE_RANGES, FEATURE_NAMES, BEST_REGRESSOR_PATH, RISK_CATEGORIES,
    SYSTEM_NAME, SYSTEM_VERSION, SYSTEM_TAGLINE,
)
from utils import predict_full_pipeline, validate_input, CONTRIBUTION_DISCLAIMER


def get_risk_color(risk_category: str) -> str:
    """Return a color associated with the risk category."""
    colors = {
        "Normal": "#2ecc71",
        "Elevated": "#f39c12",
        "Hypertension Stage 1": "#e67e22",
        "Hypertension Stage 2": "#e74c3c",
    }
    return colors.get(risk_category, "#95a5a6")


def render_bp_gauge(value: float, label: str, uncertainty_range: list = None):
    """Render a BP metric with status indicator and uncertainty range."""
    if label == "Systolic":
        if value < 120:
            delta_color, status = "normal", "Normal"
        elif value < 130:
            delta_color, status = "off", "Elevated"
        elif value < 140:
            delta_color, status = "inverse", "Stage 1"
        else:
            delta_color, status = "inverse", "Stage 2"
    else:
        if value < 80:
            delta_color, status = "normal", "Normal"
        elif value < 90:
            delta_color, status = "inverse", "Stage 1"
        else:
            delta_color, status = "inverse", "Stage 2"

    range_str = ""
    if uncertainty_range:
        range_str = f" ({uncertainty_range[0]:.0f}-{uncertainty_range[1]:.0f})"

    st.metric(
        label=f"{label} BP",
        value=f"{value:.1f} mmHg{range_str}",
        delta=status,
        delta_color=delta_color,
    )


@st.cache_resource
def load_models():
    """Load all artifacts once (cached by Streamlit)."""
    from models import load_all_models
    return load_all_models()


def main():
    """Main Streamlit UI."""
    st.set_page_config(
        page_title=f"{SYSTEM_NAME} -- BP Prediction",
        page_icon="🩺",
        layout="wide",
    )

    st.markdown("""
    <style>
        .main-header {
            text-align: center; padding: 1rem 0;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; border-radius: 10px; margin-bottom: 2rem;
        }
        .risk-badge {
            display: inline-block; padding: 0.5rem 1.5rem;
            border-radius: 25px; font-size: 1.2rem; font-weight: bold;
            color: white; text-align: center;
        }
        .confidence-bar {
            background: #e0e0e0; border-radius: 10px; height: 20px;
            overflow: hidden; margin-top: 5px;
        }
        .confidence-fill {
            height: 100%; border-radius: 10px;
            transition: width 0.3s ease;
        }
        .warning-box {
            background: #fff3cd; border: 1px solid #ffc107;
            border-radius: 8px; padding: 0.75rem; margin: 0.5rem 0;
            color: #856404;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="main-header">
        <h1>{SYSTEM_NAME}</h1>
        <p>{SYSTEM_TAGLINE}</p>
        <p style="font-size: 0.75rem; opacity: 0.7;">v{SYSTEM_VERSION}</p>
    </div>
    """, unsafe_allow_html=True)

    if not os.path.exists(BEST_REGRESSOR_PATH):
        st.error("No trained model found! Run `python main.py train` first.")
        st.code("python main.py train", language="bash")
        return

    try:
        regressor, scaler, classifier, metadata = load_models()
        reg_name = metadata.get("regressor_name", "?")
        st.sidebar.success(f"Regressor: **{reg_name}** (main prediction)")
    except Exception as e:
        st.error(f"Failed to load models: {e}")
        return

    st.sidebar.header("Patient Data Input")

    features = {}
    features["age"] = st.sidebar.slider("Age", 20, 80, 45, 1)
    features["bmi"] = st.sidebar.slider("BMI", 15.0, 40.0, 25.0, 0.1)
    features["heart_rate"] = st.sidebar.slider("Heart Rate (bpm)", 50, 120, 72, 1)
    features["sodium"] = st.sidebar.slider("Sodium (mEq/L)", 120, 150, 138, 1)
    features["potassium"] = st.sidebar.slider("Potassium (mEq/L)", 3.0, 5.5, 4.2, 0.1)
    features["stress_level"] = st.sidebar.slider("Stress Level", 1, 10, 5, 1)
    features["activity_level"] = st.sidebar.slider("Activity Level", 1, 10, 5, 1)

    predict_clicked = st.sidebar.button("Predict", use_container_width=True, type="primary")

    if predict_clicked:
        is_valid, errors = validate_input(features)
        if not is_valid:
            for err in errors:
                st.sidebar.error(err)
            return

        prediction = predict_full_pipeline(features, regressor, scaler, metadata)

        # --- Warnings ---
        warnings = prediction.get("warnings", [])
        if warnings:
            for w in warnings:
                st.markdown(f'<div class="warning-box">&#9888; {w}</div>',
                            unsafe_allow_html=True)

        st.header("Prediction Results")

        # --- BP Values + Uncertainty ---
        unc = prediction.get("uncertainty", {})
        col1, col2, col3 = st.columns(3)
        with col1:
            render_bp_gauge(prediction["systolic_bp"], "Systolic",
                           unc.get("sbp_range"))
        with col2:
            render_bp_gauge(prediction["diastolic_bp"], "Diastolic",
                           unc.get("dbp_range"))
        with col3:
            risk_color = get_risk_color(prediction["risk_category"])
            conf = prediction.get("confidence_score", 0)
            conf_color = "#2ecc71" if conf > 0.5 else ("#f39c12" if conf > 0.2 else "#e74c3c")
            st.markdown(f"""
            <div style="text-align: center; padding: 1rem;">
                <p style="font-size: 0.875rem; color: #666;">Risk Category</p>
                <div class="risk-badge" style="background-color: {risk_color};">
                    {prediction['risk_category']}
                </div>
                <p style="font-size: 0.8rem; color: #888; margin-top: 0.5rem;">
                    Confidence: {conf:.0%}
                </p>
                <div class="confidence-bar">
                    <div class="confidence-fill"
                         style="width: {conf*100:.0f}%; background: {conf_color};"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # --- Risk Explanation ---
        explanation = prediction.get("explanation", {})
        risk_explain = explanation.get("risk_explanation", {})
        if risk_explain.get("reason"):
            st.info(f"**Why this risk?** {risk_explain['reason']}")

        # --- Feature Contributions (with percentages) ---
        st.subheader("Why This Prediction?")
        contribs = prediction.get("top_contributors", [])
        if contribs:
            # Use pct_contribution if available
            display_cols = {
                "feature": "Feature",
                "value": "Patient Value",
                "pct_contribution": "Impact %",
                "sbp_contribution": "SBP Impact",
                "dbp_contribution": "DBP Impact",
            }
            contrib_df = pd.DataFrame(contribs)
            available = [k for k in display_cols if k in contrib_df.columns]
            contrib_df = contrib_df[available].rename(columns=display_cols)

            col_chart, col_table = st.columns([2, 1])
            with col_chart:
                chart_data = pd.DataFrame({
                    "Feature": [c["feature"] for c in contribs],
                    "SBP Impact": [c["sbp_contribution"] for c in contribs],
                    "DBP Impact": [c["dbp_contribution"] for c in contribs],
                })
                st.bar_chart(chart_data.set_index("Feature"))
            with col_table:
                st.dataframe(contrib_df, use_container_width=True, hide_index=True)

            # Structured explanation text
            explain_text = explanation.get("text", "")
            if explain_text:
                st.success(explain_text)
            else:
                top = contribs[0]
                direction = "increases" if top["sbp_contribution"] > 0 else "decreases"
                st.info(
                    f"**Key Driver:** Your **{top['feature']}** ({top['value']}) "
                    f"{direction} BP the most. "
                    f"Uncertainty: +/- {unc.get('sbp_error', 5):.1f} mmHg SBP, "
                    f"+/- {unc.get('dbp_error', 3):.1f} mmHg DBP."
                )
        else:
            st.info("Feature contributions not available for this model type.")

        # --- Drift / OOD Indicator ---
        drift = explanation.get("drift", {})
        if drift.get("is_ood"):
            st.warning(
                f"**Out-of-Distribution Input** (extremeness: {drift['extremeness']:.2f}). "
                "The model's uncertainty has been widened and confidence reduced. "
                f"Uncertainty scale factor: {unc.get('scale_factor', 1.0):.2f}x."
            )

        # --- Contribution Disclaimer ---
        st.caption(CONTRIBUTION_DISCLAIMER)

        st.divider()
        st.subheader("Patient Summary")
        st.dataframe(
            pd.DataFrame([features]).T.rename(columns={0: "Value"}),
            use_container_width=True,
        )

        with st.expander("Raw Prediction JSON"):
            st.json(prediction)
    else:
        st.info("Adjust patient parameters in the sidebar and click **Predict**.")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("### Normal")
            st.caption("SBP < 120 AND DBP < 80")
        with col2:
            st.markdown("### Elevated")
            st.caption("SBP 120-129 AND DBP < 80")
        with col3:
            st.markdown("### Stage 1")
            st.caption("SBP 130-139 OR DBP 80-89")
        with col4:
            st.markdown("### Stage 2")
            st.caption("SBP >= 140 OR DBP >= 90")


if __name__ == "__main__":
    main()
