# Model Card — Fraud Detection Model

**Project ID:** ZNP-DS-06  
**Model Version:** fraud-model-v1.0  
**Dataset Version:** paysim-baseline-v1.0  
**Algorithm:** Logistic Regression  
**Framework:** Python, pandas, scikit-learn

## 1. Model Overview

This model identifies potentially fraudulent financial transactions using historical synthetic transaction data from PaySim.

It provides fraud probability scores that can be used by the monitoring service to identify changes in transaction behaviour.

## 2. Intended Use

- Fraud detection in synthetic financial transactions.
- Monitoring changes in transaction patterns.
- Supporting analyst investigation.
- Identifying potential model degradation.

This model is intended for educational and experimental monitoring purposes, not real-world financial decisions.

## 3. Dataset Information

- Dataset: PaySim synthetic financial transaction dataset.
- Baseline dataset: baseline.csv
- Data version: paysim-baseline-v1.0
- Training split: 80%
- Validation split: 20%
- Split strategy: Chronological, based on transaction step.

## 4. Features Used

| Feature | Description |
|---|---|
| amount | Transaction amount |
| step | Transaction time step |
| type | Transaction category |

**Target variable:** isFraud

- 0: Legitimate transaction
- 1: Fraudulent transaction

## 5. Model Architecture

The model uses Logistic Regression with class balancing to address the imbalanced fraud classification problem.

Preprocessing includes:
- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- Logistic Regression classifier.
- Classification threshold: 0.5.

## 6. Evaluation Metrics

The model is evaluated using:

- Precision
- Recall
- F1 Score
- ROC-AUC
- Average Precision
- Confusion Matrix

Actual evaluation values are stored in `reports/model_metrics.json`.

## 7. Monitoring Strategy

The monitoring service evaluates:

- Numerical feature drift using KS tests and PSI.
- Categorical distribution drift using PSI.
- Missing feature rates.
- Prediction score distribution.
- Sample counts.
- Label availability.
- Model performance when ground-truth labels are complete.

## 8. Known Limitations

- Trained on synthetic transaction data.
- Limited to three input features.
- Performance may change under unseen transaction patterns.
- Incomplete labels prevent reliable performance evaluation.
- Drift detection does not automatically establish model degradation.
- Alerts require analyst review.

## 9. Versioning

| Component | Version |
|---|---|
| Model | fraud-model-v1.0 |
| Dataset | paysim-baseline-v1.0 |
| Fixture | 1.0 |
| Monitoring service | 1.0 |

## 10. Conclusion

The Logistic Regression model provides a baseline fraud classification system. The accompanying monitoring service evaluates changes in input distributions, missing features and prediction scores to support informed model review and retraining decisions.