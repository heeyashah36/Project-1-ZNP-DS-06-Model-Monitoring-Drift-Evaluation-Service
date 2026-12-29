
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
import tempfile
import json
import os

from monitoring.drift_detector import monitor_window

app = FastAPI(
    title="Model Monitoring & Drift Evaluation Service",
    description="ZNP-DS-06 Fraud Model Monitoring API",
    version="1.0.0"
)

REPORT_PATH = Path("reports/alerts_report.json")
BASELINE_PATH = Path("reports/baseline_profile.json")
MODEL_PATH = Path("models/fraud_model.joblib")


@app.get("/")
def home():
    return {
        "project": "ZNP-DS-06",
        "service": "Model Monitoring & Drift Evaluation",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_available": MODEL_PATH.exists(),
        "baseline_available": BASELINE_PATH.exists()
    }


@app.get("/baseline")
def get_baseline():
    if not BASELINE_PATH.exists():
        raise HTTPException(404, "Baseline profile not found")

    with open(BASELINE_PATH) as f:
        return json.load(f)


@app.get("/alerts")
def get_alerts():
    if not REPORT_PATH.exists():
        raise HTTPException(404, "Alerts report not found")

    with open(REPORT_PATH) as f:
        return json.load(f)


@app.post("/monitor")
async def monitor_uploaded_window(
    file: UploadFile = File(...)
):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Please upload a CSV file")

    if not MODEL_PATH.exists():
        raise HTTPException(503, "Baseline model not found")

    content = await file.read()

    if not content:
        raise HTTPException(400, "Uploaded file is empty")

    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "File exceeds 20 MB limit")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".csv", delete=False
        ) as temp:
            temp.write(content)
            temp_path = temp.name

        result = monitor_window(temp_path)

        return result

    except Exception as error:
        raise HTTPException(
            400, f"Monitoring failed: {str(error)}"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.get("/fixtures/{fixture_name}")
def monitor_fixture(fixture_name: str):

    allowed = {
        "stable",
        "seasonal",
        "feature_shift",
        "missing_feature",
        "delayed_labels",
        "performance_degradation"
    }

    if fixture_name not in allowed:
        raise HTTPException(404, "Fixture not found")

    path = Path("data/fixtures") / f"{fixture_name}.csv"

    if not path.exists():
        raise HTTPException(404, "Fixture file missing")

    return monitor_window(path)


@app.get("/model-info")
def model_info():

    if not BASELINE_PATH.exists():
        raise HTTPException(404, "Model profile not found")

    with open(BASELINE_PATH) as f:
        profile = json.load(f)

    return {
        "model_version": profile["model_version"],
        "data_version": profile["data_version"],
        "features": profile["features"],
        "score_percentiles": profile["score_percentiles"]
    }