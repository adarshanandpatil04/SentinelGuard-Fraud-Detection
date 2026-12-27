# Project 1 checklist
Tested = run in the build environment. Code = written, not run.

| PDF item | Status |
|---|---|
| Data fields, imbalance handling, SMOTE, threshold | Tested (synthetic data) |
| Logistic Regression, Random Forest, Isolation Forest, autoencoder | Tested |
| Recall > 80%, false positives < 5%, < 100 ms | Met on synthetic data, scoring without explanations |
| XGBoost, SHAP, grid search, Optuna | Code |
| Streamlit dashboard, alerts, FastAPI, prediction log, Docker | Code |
| Prometheus, Grafana, alert rules | Code |
| Drift: PSI tested, Evidently | Code |
| EDA charts | See docs/eda.png after running eda.py |
| PyTorch Geometric GNN (synthetic rings) | Code |
| Federated, agents, ring scoring | Tested, simple versions |
| Online learning | Tested with SGD; River is code |
| Bedrock cheque review | Code, needs AWS account |
| EC2, S3, Lambda, API Gateway, SageMaker, CloudWatch | Not deployed; local stand-ins for EC2, S3, Lambda |
| Kaggle credit-card data | Loader written, needs the file |
| GitHub upload, demo video, screenshots | Student |
