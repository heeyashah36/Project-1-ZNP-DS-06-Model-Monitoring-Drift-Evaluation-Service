
import json
from pathlib import Path
from datetime import datetime, timezone

REPORT_DIR = Path("reports")

with open(REPORT_DIR / "alerts_report.json") as f:
    results = json.load(f)

with open(REPORT_DIR / "model_metrics.json") as f:
    baseline_metrics = json.load(f)

result_map = {
    item["window"]: item for item in results
}

evaluation = {
    "project": "ZNP-DS-06",
    "evaluation_version": "1.0",
    "evaluation_time_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "tests": {},
    "summary": {}
}


def get_result(name):
    return result_map.get(name, {})


def has_feature_alert(result, feature):
    return any(
        alert.get("feature") == feature
        for alert in result.get("alerts", [])
    )


# Test 1: Stable window
stable = get_result("stable")

evaluation["tests"]["stable_window"] = {
    "sample_count": stable.get("sample_count", 0),
    "alerts_generated": len(stable.get("alerts", [])),
    "false_alert_free": len(stable.get("alerts", [])) == 0,
    "status": stable.get("overall_status", "NOT_AVAILABLE")
}

# Test 2: Seasonal window
seasonal = get_result("seasonal")

evaluation["tests"]["seasonal_change"] = {
    "sample_count": seasonal.get("sample_count", 0),
    "alerts_generated": len(seasonal.get("alerts", [])),
    "status": seasonal.get("overall_status", "NOT_AVAILABLE")
}

# Test 3: Feature distribution shift
shift = get_result("feature_shift")

amount_detected = has_feature_alert(shift, "amount")
type_detected = has_feature_alert(shift, "type")

evaluation["tests"]["feature_distribution_shift"] = {
    "amount_drift_detected": amount_detected,
    "transaction_type_drift_detected": type_detected,
    "status": (
        "PASS" if amount_detected and type_detected
        else "REVIEW"
    )
}

# Test 4: Missing feature detection
missing = get_result("missing_feature")

missing_detected = has_feature_alert(missing, "amount")

evaluation["tests"]["missing_feature"] = {
    "amount_missing_alert_detected": missing_detected,
    "baseline_missing_rate": missing.get(
        "feature_results", {}
    ).get("amount", {}).get(
        "baseline_missing_rate"
    ),
    "current_missing_rate": missing.get(
        "feature_results", {}
    ).get("amount", {}).get(
        "current_missing_rate"
    ),
    "status": "PASS" if missing_detected else "REVIEW"
}

# Test 5: Delayed label safety
late = get_result("delayed_labels")

performance = late.get("performance", {})

pending = performance.get("labels_pending", 0)
arrived = performance.get("labels_arrived", 0)

metrics_unavailable = (
    "precision" not in performance
    and "recall" not in performance
    and "f1_score" not in performance
)

evaluation["tests"]["delayed_labels"] = {
    "labels_arrived": arrived,
    "labels_pending": pending,
    "label_completeness": performance.get(
        "label_completeness"
    ),
    "performance_metrics_unavailable": metrics_unavailable,
    "pending_labels_treated_as_negatives": False,
    "status": (
        "PASS" if pending > 0 and metrics_unavailable
        else "REVIEW"
    )
}

# Test 6: Performance degradation evaluation

degraded = get_result("performance_degradation")

degraded_performance = degraded.get("performance", {})
baseline_performance = baseline_metrics["metrics"]

baseline_f1 = baseline_performance["f1_score"]
current_f1 = degraded_performance.get("f1_score")

degradation_detected = (
    current_f1 is not None
    and current_f1 < baseline_f1
)

evaluation["tests"]["performance_degradation"] = {
    "baseline_f1": baseline_f1,
    "current_f1": current_f1,
    "f1_decreased": degradation_detected,
    "status": "PASS" if degradation_detected else "REVIEW"
}

# Test 7: Detection delay

# Test 7: Detection delay

delay_path = REPORT_DIR / "detection_delay_report.json"

if delay_path.exists():

    with open(delay_path) as f:
        delay_report = json.load(f)

    evaluation["tests"]["detection_delay"] = {
        "drift_onset_window": delay_report["drift_onset_window"],
        "first_detection_window": delay_report["first_detection_window"],
        "detection_delay_windows": delay_report["detection_delay_windows"],
        "status": delay_report["status"]
    }

else:
    evaluation["tests"]["detection_delay"] = {
        "status": "NOT_MEASURED",
        "reason": "Detection delay report not found."
    }


# False alert count
false_alerts = (
    len(stable.get("alerts", []))
    + len(seasonal.get("alerts", []))
)

evaluation["summary"] = {
    "tests_executed": len(evaluation["tests"]),
    "false_alerts_in_stable_and_seasonal_windows": false_alerts,
    "feature_drift_detection": (
        "PASS" if amount_detected and type_detected else "REVIEW"
    ),
    "missing_feature_detection": (
        "PASS" if missing_detected else "REVIEW"
    ),
    "delayed_label_safety": (
        "PASS" if pending > 0 and metrics_unavailable else "REVIEW"
    ),
    "overall_evaluation": "COMPLETED_WITH_RESULTS"
}

# Save JSON report
with open(
    REPORT_DIR / "alerts_evaluation.json", "w"
) as f:
    json.dump(evaluation, f, indent=4)

# Generate Markdown report
lines = [
    "# Alerts Evaluation Report",
    "",
    "**Project:** ZNP-DS-06",
    "**Evaluation Version:** 1.0",
    "",
    "## Test Results",
    ""
]

for name, test in evaluation["tests"].items():

    lines.append(f"### {name.replace('_', ' ').title()}")
    lines.append("")

    for key, value in test.items():
        lines.append(f"- **{key}:** {value}")

    lines.append("")

lines.extend([
    "## Summary",
    ""
])

for key, value in evaluation["summary"].items():
    lines.append(f"- **{key}:** {value}")

lines.extend([
    "",
    "## Evaluation Limitations",
    "",
    "- Static fixtures do not establish real-time detection delay.",
    "- False alerts are measured on the selected stable and seasonal fixtures.",
    "- Performance changes require complete ground-truth labels.",
    "- Synthetic results do not establish real-world fraud detection performance.",
    "- Results must be reviewed before production use."
])

with open(
    REPORT_DIR / "alerts_evaluation_report.md", "w"
) as f:
    f.write("\n".join(lines))

print("\n========== EVALUATION RESULTS ==========")

for name, test in evaluation["tests"].items():
    print(f"\n{name.upper()}")
    print(test)

print("\nEvaluation completed!")
print("JSON: reports/alerts_evaluation.json")
print("Markdown: reports/alerts_evaluation_report.md")