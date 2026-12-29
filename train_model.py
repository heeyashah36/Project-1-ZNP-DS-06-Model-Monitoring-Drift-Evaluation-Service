
import pandas as pd
import numpy as np
import json
import joblib
import sklearn

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# Project configuration
DATA_PATH = Path("data/baseline.csv")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

MODEL_VERSION = "fraud-model-v1.0"
DATA_VERSION = "paysim-baseline-v1.0"

# Load baseline dataset
print("Loading baseline data...")
df = pd.read_csv(DATA_PATH)
df = df.sort_values("step").reset_index(drop=True)

# Selected model features
FEATURES = ["amount", "step", "type"]
TARGET = "isFraud"

X = df[FEATURES]
y = df[TARGET]

# Chronological training/validation split
split = int(len(df) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("Training transactions:", len(X_train))
print("Validation transactions:", len(X_test))

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), ["amount", "step"]),
        ("categorical", OneHotEncoder(
            handle_unknown="ignore"
        ), ["type"])
    ]
)

# Model pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# Train model
print("\nTraining fraud detection model...")
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Evaluation metrics
metrics = {
    "precision": float(
        precision_score(y_test, predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, predictions, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, predictions, zero_division=0)
    ),
    "roc_auc": float(
        roc_auc_score(y_test, probabilities)
    ),
    "average_precision": float(
        average_precision_score(y_test, probabilities)
    ),
    "confusion_matrix": confusion_matrix(
        y_test, predictions
    ).tolist(),
    "validation_samples": len(y_test),
    "actual_fraud_cases": int(y_test.sum())
}

# Baseline feature statistics
baseline_profile = {}

for feature in FEATURES:
    series = X_train[feature]

    if pd.api.types.is_numeric_dtype(series):
        baseline_profile[feature] = {
            "type": "numeric",
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std()),
            "percentiles": {
                str(p): float(series.quantile(p / 100))
                for p in [5, 25, 50, 75, 95]
            },
            "missing_rate": float(series.isna().mean())
        }
    else:
        baseline_profile[feature] = {
            "type": "categorical",
            "frequencies": {
                str(k): float(v)
                for k, v in series.value_counts(
                    normalize=True, dropna=False
                ).items()
            },
            "missing_rate": float(series.isna().mean())
        }

# Baseline prediction score distribution
score_percentiles = {
    str(p): float(np.percentile(probabilities, p))
    for p in [5, 25, 50, 75, 95, 99]
}

# Save trained model
joblib.dump(model, MODEL_DIR / "fraud_model.joblib")

# Save baseline profile
profile_output = {
    "model_version": MODEL_VERSION,
    "data_version": DATA_VERSION,
    "features": FEATURES,
    "feature_statistics": baseline_profile,
    "score_percentiles": score_percentiles
}

with open(REPORT_DIR / "baseline_profile.json", "w") as f:
    json.dump(profile_output, f, indent=4)

# Save model performance and metadata
model_report = {
    "model_version": MODEL_VERSION,
    "data_version": DATA_VERSION,
    "algorithm": "Logistic Regression",
    "training_samples": len(X_train),
    "validation_samples": len(X_test),
    "features": FEATURES,
    "threshold": 0.5,
    "metrics": metrics,
    "sklearn_version": sklearn.__version__
}

with open(REPORT_DIR / "model_metrics.json", "w") as f:
    json.dump(model_report, f, indent=4)

# Display results
print("\n========== MODEL RESULTS ==========")

for name, value in metrics.items():
    print(f"{name}: {value}")

print("\nModel saved: models/fraud_model.joblib")
print("Baseline profile saved: reports/baseline_profile.json")
print("Metrics saved: reports/model_metrics.json")

print("\nBaseline model training completed!")
