# FraudGuard

FraudGuard is a small Flask and scikit-learn project for credit card fraud screening. It has a validated training pipeline, threshold-based inference, held-out metrics, basic operational counters, delayed ground-truth feedback, and CI/container configuration.

## Audit summary

The original project had a Flask form and Decision Tree, but trained preprocessing on the complete dataset before splitting, used a non-stratified split, and saved the scaler separately from the classifier. The app created a synthetic classifier when no model existed, while the page presented hard-coded performance numbers. The notebook also evaluated on its training rows. The revised service fails readiness without a real trained artifact and reports metrics only from the current training run's held-out labeled test set.

## Architecture

```mermaid
flowchart LR
  CSV[Original labeled CSV] --> Train[Validate, split, fit sklearn pipeline]
  Train --> MLflow[Optional MLflow local tracking]
  Train --> Candidate[Candidate artifact and test gate]
  Candidate --> Approved[Approved model artifact]
  Approved --> API[Flask API / Gunicorn]
  UI[Responsive dashboard] --> API
  API --> Events[Process counters and latency]
  API --> Feedback[Delayed verified labels]
  DVC[DVC data and pipeline metadata] --> CSV
```

## Repository layout

- `app.py`: Flask health, readiness, prediction, metrics, model info, and feedback endpoints.
- `train_model.py`: strict CSV validation, stratified train/validation/test split, candidate comparison, pipeline persistence, quality gate, and optional MLflow logging.
- `retrain.py`: minimum-size check and the same gated training path for new labeled data.
- `static/index.html`: responsive UI backed by live endpoints.
- `tests/`: input, schema, preprocessing, metric, readiness, and feedback tests.
- `dvc.yaml`, `params.yaml`: reproducible training stage and parameter declarations.
- `Dockerfile`, `render.yaml`, `.github/workflows/ci.yml`: deployment and CI setup.

## Dataset

Use the Kaggle `creditcard.csv` dataset locally. It must contain `V1` through `V28`, `Amount`, and binary `Class` columns. `Time` is ignored. The file is intentionally excluded from Git. Put it at `data/raw/creditcard.csv` or provide a path with `--csv`. Training removes exact duplicate rows and invalid target values, rejects missing class labels/invalid schema, and imputes feature gaps within the training-only pipeline. It requires both classes and at least five examples per class.

## Local setup (PowerShell)

```powershell
cd fraudguard
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-train.txt
python app.py
```

Linux/macOS:

```bash
cd fraudguard
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-train.txt
python app.py
```

Without an artifact, `/api/health` reports `model_ready: false`, `/api/ready` returns 503, and predictions return 503. No synthetic model is created.

## Training and evaluation

```powershell
python train_model.py --csv data/raw/creditcard.csv --threshold 0.5
```

The pipeline compares class-weighted Decision Tree and Random Forest candidates using validation PR-AUC. It evaluates the selected model once on the held-out test partition and records precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, false-positive rate, and false-negative rate. The default promotion gate requires nonzero test recall and PR-AUC above the test-set fraud prevalence. Change the gate only with a documented operational requirement. Existing approved model files remain if a candidate fails. The saved artifact contains the fitted preprocessing and estimator together.

`model/evaluation.json` records actual run information and is generated only by training on a labeled dataset. No performance numbers are bundled with this repository.

## Readable transaction demo (BankSim)

The project also supports a named-input demo model trained with the BankSim simulated-payment dataset. It has 594,643 simulated transaction rows and the fields `step`, `customer`, `category`, `amount`, and `fraud` (plus other simulation fields). The training code uses merchant category and amount, and derives prior-only customer behavior features: transaction count, average past amount, and time since the prior transaction. Customer IDs are used only to group prior history and are excluded from model features. Age, gender, and postal codes are excluded.

Download `bs140513_032310.csv` from the [BankSim Kaggle dataset](https://www.kaggle.com/datasets/ntnu-testimon/banksim1) into `data/raw/bs140513_032310.csv`, then run:

```powershell
python train_banksim.py --csv data/raw/bs140513_032310.csv
```

The checked-in `.gitignore` excludes raw datasets and model artifacts. BankSim is licensed CC BY-NC-SA 4.0; keep the data and derived model local unless your use and distribution satisfy that license. Cite the [BankSim project source](https://github.com/prinz-nussknacker/banksim1) when using it.

BankSim is synthetic research data. Its held-out scores are useful for checking this demo pipeline only; they are not estimates of performance on real transactions. The app selects `model/fraud_model_banksim.joblib` when that local artifact exists. Set `MODEL_PATH` explicitly to select another compatible artifact.

With the BankSim artifact, the UI asks for amount, merchant category, time, and a browser-generated pseudonymous demo account key. The API hashes the key and keeps only running history aggregates in process memory; these aggregates reset when the server restarts. The first score for a key has no prior-transaction context. The form never asks for a name, full card number, CVV, or address.

## MLflow

Training installs MLflow through `requirements-train.txt` and logs an experiment named `FraudGuard` to the default local `mlruns/` directory.

```powershell
mlflow ui --backend-store-uri ./mlruns
```

Visit `http://127.0.0.1:5000`. MLflow is optional for inference. Registration in a remote model registry is not configured; provide a tracking URI and registry backend before using a shared lifecycle.

## DVC

Install DVC when needed: `python -m pip install dvc`. Initialize once with `dvc init`, then track a private dataset with `dvc add data/raw/creditcard.csv`. Commit the generated `.dvc` pointer and configure an access-controlled remote:

```powershell
dvc remote add -d secure-storage <your-private-remote>
dvc push
dvc repro
```

Do not commit credentials or financial CSV contents. The repository includes a training stage, but DVC's `.dvc` metadata and remote credentials must be initialized for the storage provider you select. Model artifacts are ignored by Git and tracked as DVC outputs.

## API

- `GET /api/health`: process status and model source/readiness.
- `GET /api/ready`: readiness probe (503 until a compatible model exists).
- `GET /api/model-info`: metadata or 503 if unavailable.
- `GET /api/metrics`: in-process prediction volume, flagged volume, errors, latency, and held-out metrics when available. These counters reset on process restart and are not a durable monitoring database.
- `POST /api/predict`: with the original dataset model, send `{"amount": 12.5, "features": [0, ... 28 values ...]}`. With the BankSim model, send `{"amount": 12.5, "category": "es_food", "customer_key": "demo-user-1234", "transaction_time": "2026-12-30T12:00:00Z"}`. BankSim history features are calculated from earlier requests for that pseudonymous key.
- `POST /api/predict/batch`: `{"transactions": [{...}]}`; maximum 500.
- `POST /api/feedback`: `{"prediction_id":"...", "actual_label":"fraud"}`. Accepts verified delayed outcomes into local JSONL. Secure persistent storage and authentication are needed before public use.

All prediction responses include class, probability, configured threshold, timestamp, model version, and source. Client errors use a stable `{ "error": { "code", "message" } }` shape.

## Monitoring and retraining

Basic request volume, fraud flag count, rolling probability mean, errors, latency, and a rolling feature mean-shift signal are exposed at `/api/metrics`; the feature signal compares at least 30 recent in-process inputs to training-set means and standard deviations. It is a coarse alert, not a statistical drift verdict, and resets with the process. Ground-truth performance is shown only from held-out training data. The feedback endpoint records labels but does not yet join labels to the original prediction payload or compute online quality metrics. Durable telemetry and a fuller reference-backed detector need an external monitoring store.

Use only verified labeled outcomes for retraining:

```powershell
python retrain.py --csv data/verified/new_labels.csv --minimum-rows 1000 --threshold 0.5
```

The workflow validates schema, label sufficiency, compares candidates, evaluates the held-out test partition, tracks an MLflow run, and promotes only after the configured gate. Keep prior artifacts/versioned DVC outputs for rollback. Drift alone does not trigger training. Human review and stronger candidate-vs-approved statistical gates are recommended before production banking use.

## Tests and CI

```powershell
python -m pytest -q
ruff check app.py train_model.py retrain.py tests
```

GitHub Actions runs compile checks, Ruff, pytest, and a Docker build without needing the dataset. Deployment credentials belong in GitHub Secrets if a deployment workflow is added; this repository only validates CI and Render configuration.

## Docker

Build from this directory:

```powershell
docker build -t fraudguard .
docker run --rm -p 10000:10000 -v "${PWD}/model:/app/model:ro" fraudguard
```

An artifact must be placed in `model/fraud_model.joblib` or mounted there. `docker-compose.yml` also mounts monitoring storage. The image runs as a non-root user and does not copy local data or artifacts.

## Render

`render.yaml` builds the Flask app and uses `/api/ready` as its health check. Add a compatible trained artifact through an approved artifact-storage or build process; do not enable a demo fallback. Set `MODEL_PATH`, `FRAUD_THRESHOLD`, and (if desired) `FEEDBACK_PATH` in the service environment. The free instance filesystem is ephemeral, so feedback persistence requires an external durable store before production.

## Environment variables

| Name | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `model/fraud_model.joblib` | Approved serialized pipeline |
| `FRAUD_THRESHOLD` | `0.5` | Decision threshold, strictly between 0 and 1 |
| `FEEDBACK_PATH` | `monitoring/feedback.jsonl` | Delayed verified labels |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `PORT` | `5000` locally | Flask/Gunicorn port |
| `FRAUD_DATA` | `data/raw/creditcard.csv` | Default training CSV path |

## Limitations

The original dataset is not included. No real training run or deployment was performed here. In-process metrics reset on restart, feedback is unauthenticated and local, and no reference-backed drift detector or remote registry is configured. Treat the application as an educational prototype until those operational controls and an independently validated model are in place.
