
import streamlit as st
import pandas as pd
import requests
import json
from pathlib import Path

# Configuration
API_URL = "http://127.0.0.1:8000"
BASELINE_PATH = Path("reports/baseline_profile.json")

st.set_page_config(
    page_title="Model Monitoring | ZNP-DS-06",
    page_icon="📊",
    layout="wide"
)

# Header
st.title("Model Monitoring & Drift Evaluation")
st.caption("ZNP-DS-06 | Fraud Detection Monitoring Service")

st.divider()

# Sidebar
st.sidebar.title("Monitoring Controls")

scenario = st.sidebar.selectbox(
    "Select Monitoring Window",
    [
        "stable",
        "seasonal",
        "feature_shift",
        "missing_feature",
        "delayed_labels",
        "performance_degradation"
    ]
)

# API connection
try:
    health = requests.get(
        f"{API_URL}/health", timeout=5
    ).json()

    if health["status"] != "healthy":
        st.error("Monitoring API is unavailable.")
        st.stop()

except requests.RequestException:
    st.error(
        "Cannot connect to FastAPI. "
        "Start the API at http://127.0.0.1:8000"
    )
    st.stop()

# Load baseline
if not BASELINE_PATH.exists():
    st.error("Baseline profile not found.")
    st.stop()

with open(BASELINE_PATH) as f:
    baseline = json.load(f)

st.sidebar.success("API Connected")

st.sidebar.write(
    f"Model: {baseline['model_version']}"
)

st.sidebar.write(
    f"Dataset: {baseline['data_version']}"
)

# Fetch selected monitoring window
st.header("Monitoring Overview")

if st.button("Run Monitoring", type="primary"):

    try:
        response = requests.get(
            f"{API_URL}/fixtures/{scenario}",
            timeout=60
        )

        response.raise_for_status()

        st.session_state["monitoring_result"] = response.json()
        st.session_state["selected_scenario"] = scenario

    except requests.RequestException as error:
        st.error(f"Monitoring failed: {error}")

result = st.session_state.get("monitoring_result")

if result is not None:

    st.subheader(
        f"Results: {st.session_state['selected_scenario']}"
    )

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Transactions",
        result["sample_count"]
    )

    col2.metric(
        "Overall Status",
        result["overall_status"]
    )

    col3.metric(
        "Total Alerts",
        len(result["alerts"])
    )

    performance = result["performance"]

    completeness = performance.get(
        "label_completeness", 0
    )

    col4.metric(
        "Label Availability",
        f"{completeness:.1%}"
    )

    st.divider()

    # Feature drift
    st.subheader("Feature Drift Analysis")

    feature_data = []

    for feature, values in result["feature_results"].items():

        feature_data.append({
            "Feature": feature,
            "PSI": values.get("psi", None),
            "KS p-value": values.get("ks_p_value", None),
            "Baseline Missing": values["baseline_missing_rate"],
            "Current Missing": values["current_missing_rate"],
            "Status": values.get("drift_status", "UNKNOWN")
        })

    feature_df = pd.DataFrame(feature_data)

    st.dataframe(
        feature_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Missing Feature Comparison")

    missing_df = feature_df[
        ["Feature", "Baseline Missing", "Current Missing"]
    ].set_index("Feature")

    st.bar_chart(
        missing_df,
        alt="Baseline and current missing rates by feature"
    )

    # Score distribution
    st.subheader("Prediction Score Monitoring")

    score_info = result["score_monitoring"]

    if "percentiles" in score_info:

        score_df = pd.DataFrame(
            list(score_info["percentiles"].items()),
            columns=["Percentile", "Fraud Probability"]
        )

        st.line_chart(
            score_df.set_index("Percentile"),
            alt="Current fraud prediction score percentiles"
        )

        st.write(
            "Score PSI:",
            round(score_info["psi"], 4)
        )

    else:
        st.warning("Prediction score statistics unavailable.")

    # Performance
    st.subheader("Model Performance")

    if performance.get("status") == "INCOMPLETE":

        st.warning(
            "Performance metrics are incomplete because "
            "some ground-truth labels have not arrived."
        )

        st.write(
            "Labels arrived:",
            performance["labels_arrived"]
        )

        st.write(
            "Labels pending:",
            performance["labels_pending"]
        )

        st.write(
            "Precision, recall and F1 are unavailable."
        )

    elif "precision" in performance:

        p1, p2, p3 = st.columns(3)

        p1.metric("Precision", f"{performance['precision']:.4f}")
        p2.metric("Recall", f"{performance['recall']:.4f}")
        p3.metric("F1 Score", f"{performance['f1_score']:.4f}")

    else:
        st.info("Performance evaluation is unavailable.")

    # Alerts
    st.divider()
    st.subheader("Monitoring Alerts")

    if result["alerts"]:

        for index, alert in enumerate(result["alerts"], 1):

            severity = alert["severity"]

            if severity == "CRITICAL":
                st.error(
                    f"{severity}: {alert['reason']}"
                )
            else:
                st.warning(
                    f"{severity}: {alert['reason']}"
                )

    else:
        st.success("No monitoring alerts generated.")

    # Raw report
    with st.expander("View Complete Monitoring Report"):
        st.json(result)

else:
    st.info(
        "Select a monitoring window and click "
        "'Run Monitoring' to view results."
    )

st.divider()

st.caption(
    "ZNP-DS-06 | Model Monitoring & Drift Evaluation Service"
)