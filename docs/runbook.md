# Model Monitoring Runbook

**Project:** ZNP-DS-06 — Model Monitoring & Drift Evaluation Service

## 1. Purpose

This runbook defines the procedures for responding to model monitoring alerts, investigating drift, considering retraining and performing rollback.

## 2. Monitoring Procedure

1. Start the FastAPI monitoring service.
2. Start the Streamlit dashboard.
3. Select the transaction monitoring window.
4. Execute monitoring.
5. Review feature drift, missing rates and prediction scores.
6. Check label availability.
7. Record alerts and investigation status.

## 3. Alert Severity and Configured Thresholds

The monitoring service uses the following documented thresholds:

| Parameter | Threshold |
|---|---|
| PSI Warning | >= 0.10 |
| PSI Critical | >= 0.20 |
| KS p-value | < 0.01 |
| Missing-rate increase | >= 0.05 |
| Minimum sample count | 100 |
| Prediction-score PSI | >= 0.20 |

### Numerical Feature Alerts

- WARNING: PSI >= 0.10.
- CRITICAL: PSI >= 0.20 AND KS p-value < 0.01.

### Categorical Feature Alerts

- WARNING: PSI >= 0.10.
- CRITICAL: PSI >= 0.20.

### Missing Feature Alerts

A CRITICAL alert is generated when the missing rate increases by at least 5 percentage points compared with baseline.

### Prediction Score Alerts

A WARNING alert is generated when prediction-score PSI reaches 0.20.

### Insufficient Samples

A WARNING alert is generated when the current monitoring window contains fewer than 100 samples.

All alerts require analyst investigation. Thresholds are configurable and should be validated against representative data.


## 4. Alert Investigation

For every alert:

1. Identify the affected feature.
2. Check the current and baseline distributions.
3. Verify sample counts.
4. Check for missing or invalid values.
5. Determine whether the shift is seasonal or unexpected.
6. Record findings and assign review status.

## 5. Delayed Label Handling

- Pending labels must remain unavailable.
- Never replace missing labels with zero.
- Do not calculate complete-window performance metrics while ground truth is incomplete.
- Re-evaluate performance when all required labels arrive.
- Record label completeness and pending sample count.

## 6. Retraining Procedure

Retraining must require human approval.

1. Investigate the monitoring alerts.
2. Confirm that drift is meaningful.
3. Check data quality and label completeness.
4. Obtain approved and sufficiently labelled training data.
5. Train a candidate model separately.
6. Evaluate precision, recall, F1 and other relevant metrics.
7. Compare candidate performance against the existing model.
8. Obtain analyst and authorised reviewer approval.
9. Register the new model version.
10. Deploy only after successful validation.

## 7. Rollback Procedure

If a newly deployed model causes unacceptable performance or operational issues:

1. Stop further rollout.
2. Notify the responsible reviewer.
3. Restore the previously approved model version.
4. Verify model availability and prediction behaviour.
5. Run monitoring checks.
6. Record the rollback reason and approval.
7. Investigate the failure before another deployment.

## 8. Review States

- OPEN
- INVESTIGATING
- APPROVED
- RESOLVED
- ESCALATED

## 9. Important Safety Rule

The monitoring system generates alerts only. It does not automatically retrain, replace or roll back a model.

All model lifecycle decisions require authorised human approval.

## 10. Conclusion

This runbook establishes a controlled process for investigating drift, responding to monitoring alerts and managing model lifecycle decisions while maintaining human oversight.