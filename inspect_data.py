
import pandas as pd
import json
from pathlib import Path

# Dataset location
DATA_PATH = Path(
    "data/raw/PS_20174392719_1491204439457_log.csv"
)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place the downloaded CSV inside data/raw/"
    )

print("Reading PaySim dataset...")

chunks = pd.read_csv(DATA_PATH, chunksize=500_000)

total_rows = 0
missing_counts = None
fraud_counts = None
step_min = float("inf")
step_max = float("-inf")
columns = None

for chunk in chunks:
    total_rows += len(chunk)

    if columns is None:
        columns = list(chunk.columns)
        missing_counts = pd.Series(0, index=columns)
        fraud_counts = {}

    missing_counts += chunk.isnull().sum()

    fraud = chunk["isFraud"].value_counts()
    for label, count in fraud.items():
        fraud_counts[int(label)] = (
            fraud_counts.get(int(label), 0) + int(count)
        )

    step_min = min(step_min, chunk["step"].min())
    step_max = max(step_max, chunk["step"].max())

print("\n========== DATASET SUMMARY ==========")
print("Total transactions:", total_rows)
print("Total features:", len(columns))
print("Time range:", step_min, "to", step_max)

print("\nColumns:")
for column in columns:
    print("-", column)

print("\nMissing values:")
print(missing_counts)

print("\nFraud distribution:")
print(fraud_counts)

# Save inspection report
report = {
    "dataset": "PaySim",
    "version": "1.0",
    "source": "Kaggle - ealaxi/paysim1",
    "total_transactions": total_rows,
    "columns": columns,
    "missing_values": missing_counts.to_dict(),
    "fraud_distribution": fraud_counts,
    "step_range": [int(step_min), int(step_max)]
}

Path("reports").mkdir(exist_ok=True)

with open("reports/dataset_inspection.json", "w") as f:
    json.dump(report, f, indent=4)

print("\nInspection completed!")
print("Report saved to reports/dataset_inspection.json")