
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import ks_2samp, chisquare
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

# Configuration
BASELINE_PATH = Path("data/baseline.csv")
MODEL_PATH = Path("models/fraud_model.joblib")
FIXTURE_DIR = Path("data/fixtures")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(exist_ok=True)

FEATURES = ["amount", "step", "type"]

# Documented thresholds
THRESHOLDS = {
    "ks_p_value": 0.01,
    "psi_warning": 0.10,
    "psi_critical": 0.20,
    "missing_increase": 0.05,
    "minimum_samples": 100,
    "score_psi": 0.20
}

model = joblib.load(MODEL_PATH)
baseline = pd.read_csv(BASELINE_PATH)

# Reconstruct baseline training and validation split
split = int(len(baseline) * 0.80)

baseline_train = baseline.iloc[:split]
baseline_test = baseline.iloc[split:]

baseline_scores = model.predict_proba(
    baseline_train[FEATURES]
)[:, 1]


# Population Stability Index
def calculate_psi(reference, current, bins=10):

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    edges = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, bins + 1)
        )
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = ref_counts / len(reference)
    cur_pct = cur_counts / len(current)

    epsilon = 1e-6

    ref_pct = np.maximum(ref_pct, epsilon)
    cur_pct = np.maximum(cur_pct, epsilon)

    return float(
        np.sum(
            (cur_pct - ref_pct) *
            np.log(cur_pct / ref_pct)
        )
    )


# Categorical PSI
def categorical_psi(reference, current):

    categories = sorted(
        set(reference.dropna().unique()) |
        set(current.dropna().unique())
    )

    ref = reference.value_counts(normalize=True)
    cur = current.value_counts(normalize=True)

    ref_pct = np.array(
        [ref.get(c, 0) for c in categories]
    )

    cur_pct = np.array(
        [cur.get(c, 0) for c in categories]
    )

    epsilon = 1e-6

    ref_pct = np.maximum(ref_pct, epsilon)
    cur_pct = np.maximum(cur_pct, epsilon)

    return float(
        np.sum(
            (cur_pct - ref_pct) *
            np.log(cur_pct / ref_pct)
        )
    )


# Baseline score distribution
def score_distribution_psi(current_scores):

    return calculate_psi(
        baseline_scores,
        current_scores
    )


# Main monitoring function
def monitor_window(file_path):

    current = pd.read_csv(file_path)

    name = Path(file_path).stem

    print(f"\nMonitoring window: {name}")

    result = {
        "window": name,
        "sample_count": len(current),
        "model_version": "fraud-model-v1.0",
        "data_version": "paysim-baseline-v1.0",
        "thresholds": THRESHOLDS,
        "feature_results": {},
        "alerts": [],
        "score_monitoring": {},
        "performance": {}
    }

    # Insufficient sample check
    if len(current) < THRESHOLDS["minimum_samples"]:
        result["alerts"].append({
            "severity": "WARNING",
            "reason": "Insufficient sample count"
        })

    # Feature monitoring
    for feature in FEATURES:

        reference = baseline_train[feature]
        observed = current[feature]

        baseline_missing = float(reference.isna().mean())
        current_missing = float(observed.isna().mean())

        missing_increase = (
            current_missing - baseline_missing
        )

        feature_result = {
            "baseline_missing_rate": baseline_missing,
            "current_missing_rate": current_missing,
            "missing_rate_increase": missing_increase
        }

        if missing_increase >= THRESHOLDS["missing_increase"]:

            result["alerts"].append({
                "severity": "CRITICAL",
                "feature": feature,
                "reason": (
                    f"Missing feature alert: {feature} "
                    f"missing rate increased from "
                    f"{baseline_missing:.2%} to "
                    f"{current_missing:.2%}"
                )
            })

        # Exclude missing observations from distribution tests
        ref_clean = reference.dropna()
        cur_clean = observed.dropna()

        if len(cur_clean) == 0:
            feature_result["drift_status"] = "UNAVAILABLE"
            result["feature_results"][feature] = feature_result
            continue

        if feature in ["amount", "step"]:

            ks_stat, p_value = ks_2samp(
                ref_clean,
                cur_clean
            )

            psi = calculate_psi(
                ref_clean,
                cur_clean
            )

            feature_result.update({
                "ks_statistic": float(ks_stat),
                "ks_p_value": float(p_value),
                "psi": psi
            })

            if (
                p_value < THRESHOLDS["ks_p_value"]
                and psi >= THRESHOLDS["psi_critical"]
            ):
                severity = "CRITICAL"
                status = "DRIFT_DETECTED"

            elif psi >= THRESHOLDS["psi_warning"]:

                severity = "WARNING"
                status = "POTENTIAL_DRIFT"

            else:
                severity = None
                status = "STABLE"

        else:

            psi = categorical_psi(
                ref_clean,
                cur_clean
            )

            feature_result["psi"] = psi

            if psi >= THRESHOLDS["psi_critical"]:
                severity = "CRITICAL"
                status = "DRIFT_DETECTED"

            elif psi >= THRESHOLDS["psi_warning"]:
                severity = "WARNING"
                status = "POTENTIAL_DRIFT"

            else:
                severity = None
                status = "STABLE"

        feature_result["drift_status"] = status

        if severity:
            result["alerts"].append({
                "severity": severity,
                "feature": feature,
                "reason": (
                    f"Distribution change detected in {feature}; "
                    f"PSI={psi:.4f}"
                )
            })

        result["feature_results"][feature] = feature_result

    # Prediction score monitoring
    complete = current[FEATURES].notna().all(axis=1)
    scoring_data = current.loc[complete, FEATURES]

    result["score_monitoring"]["scored_samples"] = len(scoring_data)
    result["score_monitoring"]["unscored_samples"] = (
        len(current) - len(scoring_data)
    )

    if len(scoring_data) >= THRESHOLDS["minimum_samples"]:

        scores = model.predict_proba(scoring_data)[:, 1]

        score_psi = score_distribution_psi(scores)

        result["score_monitoring"].update({
            "psi": score_psi,
            "percentiles": {
                str(p): float(np.percentile(scores, p))
                for p in [5, 25, 50, 75, 95, 99]
            }
        })

        if score_psi >= THRESHOLDS["score_psi"]:
            result["alerts"].append({
                "severity": "WARNING",
                "feature": "model_prediction_score",
                "reason": (
                    f"Prediction score distribution changed; "
                    f"PSI={score_psi:.4f}"
                )
            })

    else:
        result["score_monitoring"]["status"] = "UNAVAILABLE"

    # Label availability and performance monitoring
    if "isFraud" in current.columns:

        available = current["isFraud"].notna()

        if "label_available" in current.columns:
            available &= current["label_available"].fillna(False)

        pending_count = len(current) - int(available.sum())

        result["performance"] = {
            "total_samples": len(current),
            "labels_arrived": int(available.sum()),
            "labels_pending": pending_count,
            "label_completeness": float(available.mean()),
            "status": "INCOMPLETE" if pending_count else "COMPLETE"
        }

        # Never calculate metrics on partial truth
        if pending_count == 0 and len(current) > 0:

            labelled = current.loc[available]
            valid = labelled[FEATURES].notna().all(axis=1)
            labelled = labelled.loc[valid]

            if len(labelled) > 0:

                predictions = model.predict(
                    labelled[FEATURES]
                )

                result["performance"].update({
                    "precision": float(
                        precision_score(
                            labelled["isFraud"],
                            predictions,
                            zero_division=0
                        )
                    ),
                    "recall": float(
                        recall_score(
                            labelled["isFraud"],
                            predictions,
                            zero_division=0
                        )
                    ),
                    "f1_score": float(
                        f1_score(
                            labelled["isFraud"],
                            predictions,
                            zero_division=0
                        )
                    ),
                    "evaluated_samples": len(labelled)
                })

        else:
            result["performance"]["metrics"] = "UNAVAILABLE"
            result["performance"]["reason"] = (
                "Ground-truth labels are incomplete. "
                "Pending labels are not treated as negatives."
            )

    # Overall status
    result["overall_status"] = (
        "ALERT" if result["alerts"] else "HEALTHY"
    )

    return result


# Monitor all fixtures
all_results = []

fixture_files = [
    "stable.csv",
    "seasonal.csv",
    "feature_shift.csv",
    "missing_feature.csv",
    "delayed_labels.csv",
    "performance_degradation.csv"
]

for filename in fixture_files:

    path = FIXTURE_DIR / filename

    if path.exists():
        result = monitor_window(path)
        all_results.append(result)

        print("Status:", result["overall_status"])
        print("Alerts:", len(result["alerts"]))


# Save complete monitoring report
with open(REPORT_DIR / "alerts_report.json", "w") as f:
    json.dump(all_results, f, indent=4, allow_nan=False)

print("\nMonitoring completed!")
print("Report saved to reports/alerts_report.json")
