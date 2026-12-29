
import pandas as pd
import numpy as np
import json
from pathlib import Path

rng = np.random.default_rng(42)

BASELINE_PATH = Path("data/baseline.csv")
FIXTURE_DIR = Path("data/fixtures")
FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

baseline = pd.read_csv(BASELINE_PATH)

baseline = baseline.sort_values("step").reset_index(drop=True)

# Use the same earliest 80% window used for model training
split = int(len(baseline) * 0.80)
baseline = baseline.iloc[:split].reset_index(drop=True)

FEATURES = ["amount", "step", "type"]

# Use the existing baseline model inputs as reference
def save_fixture(df, name, description):
    path = FIXTURE_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"Saved {name}: {len(df)} rows")

# 1. Stable window
stable = baseline.sample(
    n=min(5000, len(baseline)),
    random_state=10
).copy()

stable["transaction_id"] = [
    f"stable_{i}" for i in range(len(stable))
]

save_fixture(
    stable,
    "stable",
    "Normal distribution reference window"
)

# 2. Benign seasonal volume change
seasonal = baseline.sample(
    n=min(10000, len(baseline)),
    random_state=20
).copy()

seasonal["transaction_id"] = [
    f"seasonal_{i}" for i in range(len(seasonal))
]

save_fixture(
    seasonal,
    "seasonal",
    "Increased transaction volume with stable feature distribution"
)

# 3. Feature distribution shift
shifted = baseline.sample(
    n=min(5000, len(baseline)),
    random_state=30
).copy()

shifted["amount"] = shifted["amount"] * 3

shifted["type"] = rng.choice(
    ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"],
    size=len(shifted),
    p=[0.10, 0.35, 0.35, 0.05, 0.15]
)

shifted["transaction_id"] = [
    f"shifted_{i}" for i in range(len(shifted))
]

save_fixture(
    shifted,
    "feature_shift",
    "Amount and transaction type distribution changed"
)

# 4. Missing feature scenario
missing = baseline.sample(
    n=min(5000, len(baseline)),
    random_state=40
).copy()

missing["amount"] = missing["amount"].astype(float)

missing.loc[
    missing.sample(frac=0.15, random_state=42).index,
    "amount"
] = np.nan

missing["transaction_id"] = [
    f"missing_{i}" for i in range(len(missing))
]

save_fixture(
    missing,
    "missing_feature",
    "15 percent of amount feature values are missing"
)

# 5. Delayed labels scenario
late = baseline.sample(
    n=min(5000, len(baseline)),
    random_state=50
).copy()

late["transaction_id"] = [
    f"late_{i}" for i in range(len(late))
]

# Keep true labels separately
truth = late[["transaction_id", "isFraud"]].copy()

# Simulate only 60% labels having arrived
arrived = rng.random(len(late)) < 0.60

late["isFraud"] = late["isFraud"].where(arrived, np.nan)
late["label_available"] = arrived
late["label_arrival_status"] = np.where(
    arrived, "ARRIVED", "PENDING"
)

truth.to_csv(
    FIXTURE_DIR / "delayed_label_truth.csv",
    index=False
)

save_fixture(
    late,
    "delayed_labels",
    "40 percent labels pending; original truth stored separately"
)

# 6. Performance degradation scenario

# 6. Performance degradation scenario
degraded = shifted.copy()

# Simulate an extreme label-generation failure:
# the observed window contains no confirmed fraud cases.
# This tests whether the model's fraud predictions
# become unreliable under a changed target distribution.

degraded["isFraud"] = 0

degraded["transaction_id"] = [
    f"degraded_{i}" for i in range(len(degraded))
]

save_fixture(
    degraded,
    "performance_degradation",
    "Complete labels with an extreme change in fraud prevalence"
)

# Fixture metadata
metadata = {
    "project": "ZNP-DS-06",
    "fixture_version": "1.0",
    "random_seed": 42,
    "scenarios": {
        "stable": "Reference-like input",
        "seasonal": "Increased volume without deliberate feature shift",
        "feature_shift": "Amount and transaction type changed",
        "missing_feature": "15% amount missing",
        "delayed_labels": "40% labels pending",
        "performance_degradation": "Changed fraud-label pattern"
    },
    "delayed_label_policy": (
        "Pending labels are null and must never be treated as negatives"
    )
}

with open(
    FIXTURE_DIR / "fixture_metadata.json", "w"
) as f:
    json.dump(metadata, f, indent=4)

print("\nAll drift fixtures generated successfully!")