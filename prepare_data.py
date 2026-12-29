
import pandas as pd
import json
from pathlib import Path

# Paths
DATA_PATH = Path(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError("PaySim CSV not found.")

print("Loading PaySim dataset...")

# Load only relevant columns
df = pd.read_csv(
    DATA_PATH,
    usecols=[
        "step", "type", "amount",
        "nameOrig", "nameDest",
        "isFraud", "isFlaggedFraud"
    ]
)

print("Original rows:", len(df))

# Sort chronologically
df = df.sort_values("step").reset_index(drop=True)

# Separate earliest 60% of timeline from remaining 40%
steps = sorted(df["step"].unique())
split_index = int(len(steps) * 0.60)
baseline_end_step = steps[split_index - 1]

baseline = df[df["step"] <= baseline_end_step].copy()
monitoring = df[df["step"] > baseline_end_step].copy()

# Reproducible sampling
baseline = baseline.sample(
    n=min(30000, len(baseline)),
    random_state=42
)

monitoring = monitoring.sample(
    n=min(20000, len(monitoring)),
    random_state=42
)

# Restore chronological ordering
baseline = baseline.sort_values("step")
monitoring = monitoring.sort_values("step")

# Save fixed baseline
baseline.to_csv(
    OUTPUT_DIR / "baseline.csv",
    index=False
)

# Divide monitoring data into four chronological windows
monitoring_steps = sorted(monitoring["step"].unique())

window_groups = pd.cut(
    monitoring["step"],
    bins=4,
    labels=False,
    include_lowest=True
)

for i in range(4):
    window = monitoring[window_groups == i].copy()

    window.to_csv(
        OUTPUT_DIR / f"current_window_{i+1}.csv",
        index=False
    )

    print(
        f"Window {i+1}: {len(window)} transactions"
    )

# Save dataset metadata
metadata = {
    "project_id": "ZNP-DS-06",
    "dataset": "PaySim",
    "source": "Kaggle - ealaxi/paysim1",
    "dataset_version": "1.0",
    "random_seed": 42,
    "original_rows": len(df),
    "baseline_rows": len(baseline),
    "monitoring_rows": len(monitoring),
    "baseline_end_step": int(baseline_end_step),
    "monitoring_windows": 4,
    "label_column": "isFraud",
    "sampling_method": "Random sampling within chronological partitions",
    "license": "Verify on Kaggle dataset page",
    "access_date": "2026-12-29"
}

with open(
    OUTPUT_DIR / "dataset_metadata.json", "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\nDataset preparation completed!")
print("Baseline:", len(baseline))
print("Monitoring:", len(monitoring))
print("Total:", len(baseline) + len(monitoring))
print("Files saved inside data/")