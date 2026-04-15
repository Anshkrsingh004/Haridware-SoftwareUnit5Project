# MLOps Project: Loan Approval Classification

An end-to-end, production-oriented MLOps project without Kubernetes.

It includes:

- Data versioning with DVC
- Model training with scikit-learn
- Experiment tracking and model registry with MLflow
- FastAPI inference service
- Docker packaging
- GitHub Actions CI/CD automation

## Architecture

```text
                +----------------------+
                |  Synthetic Dataset    |
                |  data/raw/*.csv       |
                +----------+-----------+
                           |
                           v
                +----------------------+
                |        DVC           |
                | versioned data +     |
                | reproducible stages   |
                +----------+-----------+
                           |
                           v
                +----------------------+
                |   Training Script    |
                |  sklearn + MLflow    |
                +----------+-----------+
                           |
             +-------------+--------------+
             |                            |
             v                            v
   +------------------+        +----------------------+
   |  MLflow Tracking |        | MLflow Model Registry|
   |  metrics/artifacts|        |  latest production    |
   +------------------+        +----------------------+
             |
             v
   +----------------------+
   | FastAPI /predict     |
   | logs inputs + latency|
   +----------+-----------+
              |
              v
   +----------------------+
   | Docker / VM deploy   |
   +----------------------+
```

## Project Structure

```text
mlops-project/
├── data/
├── src/
├── api/
├── models/
├── .github/workflows/
├── dvc.yaml
├── Dockerfile
├── requirements.txt
├── README.md
```

## Use Case

This project predicts whether a loan application should be approved using a synthetic but realistic dataset with features such as income, credit score, debt-to-income ratio, employment history, and previous defaults.

## Setup

### Python Version

This project is validated on Python 3.11. That version is used in the Dockerfile and GitHub Actions workflow, and it is the recommended interpreter for local development as well.

### 1. Create a virtual environment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Initialize DVC

If you are starting from scratch, run:

```bash
dvc init
git add .dvc .dvcignore
```

### 3. Prepare the data remote

Before `dvc push`, configure a remote. Example:

```bash
dvc remote add -d storage ./dvc-storage
dvc remote modify storage type local
```

Then version the generated dataset:

```bash
dvc add data/raw/loan_approval.csv
dvc push
```

## Data Pipeline

Generate the dataset directly:

```bash
python -m src.generate_data --output data/raw/loan_approval.csv --rows 5000 --seed 42
```

Or reproduce it through DVC:

```bash
dvc repro
```

## Training Pipeline

Train the model and log to MLflow:

```bash
python -m src.train --data data/raw/loan_approval.csv --params params.yaml --model-dir models --report-dir reports
```

The training script will:

- load the dataset
- split into train and test sets
- train a logistic regression pipeline
- log parameters and metrics to MLflow
- save the final model artifact locally
- register the model in the MLflow Model Registry

## MLflow

By default the project uses a local MLflow store at `./mlruns`.

Override the tracking URI with:

```bash
set MLFLOW_TRACKING_URI=file:./mlruns
```

If you run a tracking server, point the API and training job to that URI instead.

## API Service

Run the FastAPI app locally:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Predict

`POST /predict`

Example payload:

```json
{
  "age": 36,
  "annual_income": 92000,
  "credit_score": 720,
  "debt_to_income": 0.22,
  "loan_amount": 18000,
  "employment_years": 9,
  "previous_defaults": 0
}
```

Example response:

```json
{
  "approval_status": "approved",
  "prediction": 1,
  "probability": 0.94,
  "model_version": "latest"
}
```

The service also exposes `GET /health` and `GET /metrics`.

## Docker

Build and run the API container:

```bash
docker build -t mlops-loan-api .
docker run --rm -p 8000:8000 -e MLFLOW_TRACKING_URI=file:/app/mlruns mlops-loan-api
```

## CI/CD

GitHub Actions runs on every push and performs:

1. dependency installation
2. dataset generation and training
3. Docker image build

The CI workflow is defined in `.github/workflows/ci.yml`.

Azure CD is defined in `.github/workflows/deploy-azure.yml` and runs automatically on pushes to `main`, with a manual `workflow_dispatch` option for redeployments.

## Deployment Without Kubernetes

### Option 1: VM

1. Provision a VM with Docker installed.
2. Copy the repository or build the image in CI and push it to a registry.
3. Run the container:

```bash
docker run -d --name loan-api -p 80:8000 -e MLFLOW_TRACKING_URI=file:/app/mlruns mlops-loan-api
```

### Option 2: Render or Railway

1. Connect the GitHub repository.
2. Use the provided Dockerfile as the build source.
3. Set `MLFLOW_TRACKING_URI` and any other environment variables.
4. Deploy the web service on port `8000`.

### Option 3: Azure App Service

This is the recommended Azure target for this project because it works cleanly with the existing FastAPI app and does not require Kubernetes.

1. Create an Azure App Service Web App on Linux using the Python 3.11 runtime stack.
2. Set the app setting `WEBSITES_PORT=8000`, `SCM_DO_BUILD_DURING_DEPLOYMENT=true`, and `ENABLE_ORYX_BUILD=true`.
3. Set `MLFLOW_TRACKING_URI=file:/home/site/wwwroot/mlruns` so the app can load the packaged MLflow registry from the deployed artifact.
4. Add the GitHub secrets `AZURE_WEBAPP_NAME` and `AZURE_WEBAPP_PUBLISH_PROFILE`.
5. Push to `main` to trigger deployment automatically, or run `.github/workflows/deploy-azure.yml` manually from the Actions tab.

Required GitHub secrets:

- `AZURE_WEBAPP_NAME`: Your Azure App Service name.
- `AZURE_WEBAPP_PUBLISH_PROFILE`: Publish profile XML from the App Service.

Minimal Azure setup commands:

```bash
az group create --name mlops-rg --location eastus
az appservice plan create --name mlops-plan --resource-group mlops-rg --is-linux --sku B1
az webapp create --resource-group mlops-rg --plan mlops-plan --name <unique-webapp-name> --runtime "PYTHON:3.11"
az webapp config appsettings set --resource-group mlops-rg --name <unique-webapp-name> --settings WEBSITES_PORT=8000 MLFLOW_TRACKING_URI=file:/home/site/wwwroot/mlruns
az webapp config set --resource-group mlops-rg --name <unique-webapp-name> --startup-file "uvicorn api.main:app --host 0.0.0.0 --port 8000"
```

## Monitoring

The API logs:

- request payloads
- inference latency
- prediction outcomes

Prometheus metrics are exposed at `/metrics`.

## Reproducibility Commands

```bash
dvc init
dvc add data/raw/loan_approval.csv
dvc push
python -m src.train --data data/raw/loan_approval.csv --params params.yaml --model-dir models --report-dir reports
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
