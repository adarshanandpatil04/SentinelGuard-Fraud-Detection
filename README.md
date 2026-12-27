# SentinelGuard
Banking fraud intelligence and explainable risk scoring (Project 1 of the internship PDF).

## Run
    pip install -r requirements.txt
    python train.py            # or: python train.py your_data.csv (same columns plus is_fraud)
    streamlit run dashboard.py
    uvicorn api:app            # POST /score
    python -m pytest -q
    docker compose up --build

## Workflow
Data → features → train/validation/test split → SMOTE on training only → compare models by PR-AUC →
cost-sensitive threshold on validation → test metrics → Isolation Forest and autoencoder → explanations.

## AWS
EC2: install Docker, copy the project, `docker compose up -d`; restrict ports to your IP.
S3: `aws s3 cp models/model.joblib s3://YOUR_BUCKET/`.
Lambda: package as a container image with `lambda_handler.handler`, including the trained model (needs the AWS runtime interface client).

## Upgrades
`sentinel/advanced.py`: rule-based agents, graph ring scoring, FedAvg, online learning, Bedrock cheque check (library functions, not in the dashboard).
`python -m sentinel.evidently_report data.csv`, `python load_test.py URL`, `template.yaml` (AWS SAM).

## Presentation outline
Problem → data and imbalance → model comparison → threshold and costs → explanations → architecture → monitoring → limits and next steps.

## Status
Synthetic data only. Not run: XGBoost, SHAP, River, Evidently, Bedrock, Docker, Grafana, AWS, dashboard, API, load test.
The graph scoring is not a PyTorch Geometric GNN, and the agents are not LLM agents. Real dataset, deployment, demo video and Optuna are pending.
