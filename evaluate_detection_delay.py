
import json
import pandas as pd

from pathlib import Path
from monitoring.drift_detector import monitor_window

FIXTURE_DIR = Path("data/fixtures")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(exist_ok=True)

# Load stable and shifted fixtures
stable = pd.read_csv(FIXTURE_DIR / "stable.csv")
shifted = pd.read_csv(FIXTURE_DIR / "feature_shift.csv")

# Combine stable data followed by shifted data
combined = pd.concat(
    [stable, shifted],
    ignore_index=True
)

window_size = 1000
drift_onset_window = len(stable) // window_size + 1

results = []

for i in range(0, len(combined), window_size):

    window = combined.iloc[i:i + window_size].copy()

    window_number = i // window_size + 1

    path = FIXTURE_DIR / f"sequence_{window_number}.csv"
    window.to_csv(path, index=False)

    result = monitor_window(path)

    detected = any(
        alert.get("feature") in ["amount", "type"]
        for alert in result["alerts"]
    )

    results.append({
        "window_number": window_number,
        "sample_count": len(window),
        "drift_detected": detected,
        "alert_count": len(result["alerts"])
    })

first_detection = next(
    (
        item["window_number"]
        for item in results
        if item["window_number"] >= drift_onset_window
        and item["drift_detected"]
    ),
    None
)

delay = (
    first_detection - drift_onset_window + 1
    if first_detection is not None
    else None
)

report = {
    "test": "Sequential Feature Drift Detection",
    "window_size": window_size,
    "drift_onset_window": drift_onset_window,
    "first_detection_window": first_detection,
    "detection_delay_windows": delay,
    "status": "DETECTED" if delay is not None else "NOT_DETECTED",
    "window_results": results
}

with open(REPORT_DIR / "detection_delay_report.json", "w") as f:
    json.dump(report, f, indent=4)

print("\n========== DETECTION DELAY RESULTS ==========")
print(json.dumps(report, indent=4))
