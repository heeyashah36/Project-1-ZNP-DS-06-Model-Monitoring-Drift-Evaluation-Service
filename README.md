

\# Model Monitoring \& Drift Evaluation Service



\*\*Project ID:\*\* ZNP-DS-06



\## Overview



A Python-based model monitoring service that evaluates fraud detection models against a fixed historical training baseline.



The service detects feature distribution changes, missing data, prediction score changes and performance degradation. It also handles delayed ground-truth labels without treating pending labels as negative cases.



\## Technology Stack



\- Python 3.12

\- Pandas and NumPy

\- Scikit-learn

\- Streamlit

\- FastAPI

\- SciPy

\- Joblib



\## Project Structure



\- `api/` - Monitoring API

\- `dashboard/` - Streamlit monitoring dashboard

\- `monitoring/` - Drift detection engine

\- `data/` - Baseline and transaction data

\- `models/` - Trained fraud detection model

\- `docs/` - Model card and operational runbook

\- `reports/` - Evaluation results and monitoring reports

\- `tests/` - Project tests



\## Monitoring Scenarios



1\. Stable transaction window

2\. Benign seasonal change

3\. Feature distribution shift

4\. Missing feature values

5\. Delayed ground-truth labels

6\. Performance degradation



\## Evaluation Results



\- Stable window: No false alerts.

\- Seasonal window: No false alerts.

\- Feature drift: Detected.

\- Missing feature: Detected.

\- Delayed labels: Pending labels excluded from performance evaluation.

\- Performance degradation: F1-score decrease detected in the synthetic stress test.

\- Detection delay: Drift detected in the first shifted window.



\## Running the Project



Activate the virtual environment:



```powershell

venv\\Scripts\\activate

```



Install dependencies:



```powershell

pip install -r requirements.txt

```



Run monitoring:



```powershell

python monitoring/drift\_detector.py

```



Run evaluation:



```powershell

python evaluate\_alerts.py

```



Run detection delay evaluation:



```powershell

python evaluate\_detection\_delay.py

```



Launch dashboard:



```powershell

python -m streamlit run dashboard/app.py

```



Run API:



```powershell

uvicorn api.main:app --reload

```



\## Documentation



Refer to:



\- `docs/model\_card.md`

\- `docs/runbook.md`

\- `reports/alerts\_evaluation\_report.md`



\## Important



This project uses synthetic transaction data for controlled model monitoring and drift evaluation. Alerts indicate conditions requiring analyst review and do not automatically retrain or roll back the model.



