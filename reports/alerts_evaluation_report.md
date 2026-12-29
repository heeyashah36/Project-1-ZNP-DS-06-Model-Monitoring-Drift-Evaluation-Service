# Alerts Evaluation Report

**Project:** ZNP-DS-06
**Evaluation Version:** 1.0

## Test Results

### Stable Window

- **sample_count:** 5000
- **alerts_generated:** 0
- **false_alert_free:** True
- **status:** HEALTHY

### Seasonal Change

- **sample_count:** 10000
- **alerts_generated:** 0
- **status:** HEALTHY

### Feature Distribution Shift

- **amount_drift_detected:** True
- **transaction_type_drift_detected:** True
- **status:** PASS

### Missing Feature

- **amount_missing_alert_detected:** True
- **baseline_missing_rate:** 0.0
- **current_missing_rate:** 0.15
- **status:** PASS

### Delayed Labels

- **labels_arrived:** 2999
- **labels_pending:** 2001
- **label_completeness:** 0.5998
- **performance_metrics_unavailable:** True
- **pending_labels_treated_as_negatives:** False
- **status:** PASS

### Performance Degradation

- **baseline_f1:** 0.0038535645472061657
- **current_f1:** 0.0
- **f1_decreased:** True
- **status:** PASS

### Detection Delay

- **drift_onset_window:** 6
- **first_detection_window:** 6
- **detection_delay_windows:** 1
- **status:** DETECTED

## Summary

- **tests_executed:** 7
- **false_alerts_in_stable_and_seasonal_windows:** 0
- **feature_drift_detection:** PASS
- **missing_feature_detection:** PASS
- **delayed_label_safety:** PASS
- **overall_evaluation:** COMPLETED_WITH_RESULTS

## Evaluation Limitations

- Static fixtures do not establish real-time detection delay.
- False alerts are measured on the selected stable and seasonal fixtures.
- Performance changes require complete ground-truth labels.
- Synthetic results do not establish real-world fraud detection performance.
- Results must be reviewed before production use.