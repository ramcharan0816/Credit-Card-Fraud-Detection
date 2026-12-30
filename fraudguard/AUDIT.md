# Repository audit and implementation record

## Repository examined

The GitHub project contained `fraudguard/app.py`, `train_model.py`, `static/index.html`, dependency files, Render configuration, a README, and the root `creditcardfraud.ipynb`. No CSV dataset or trained model artifact was present in the checked-out source.

## Existing behavior

- Flask served a single-page transaction form and a `/api/predict` route.
- The app built a synthetic Decision Tree on startup when a model artifact was missing.
- Training used an `Amount` scaler and Decision Tree, then serialized them as separate components.
- The notebook explored the original Kaggle dataset and trained a Decision Tree.
- Render's build command automatically created a demo artifact when no dataset was available.

## Critical issues found

- `Amount` was scaled before the train/test split in both notebook and script, leaking test distribution into preprocessing.
- Splitting was not stratified despite severe class imbalance.
- The synthetic fallback could answer as if a usable model were configured.
- Model features and preprocessing were maintained separately, so serving compatibility was fragile.
- The frontend contained fixed test metrics and unsupported broad claims; the notebook also scored the training set after its test evaluation.
- Input parsing did not reject booleans explicitly, and API failures did not use a consistent error structure.

## Moderate issues found

- Training skipped malformed CSV lines and coerced arbitrary bad data without recording validation details.
- Only one estimator was trained, no threshold was configurable, and no model metadata or artifact compatibility check existed.
- No tests, CI, container definition, monitoring API, feedback path, or retraining quality gate were present.
- Render installed only serving dependencies and generated a demo model at build time.

## Missing MLOps pieces addressed

- A fixed-seed, stratified train/validation/test training pipeline with preprocessing fitted only on training data.
- Tree and Random Forest candidate comparison using validation PR-AUC, labeled held-out evaluation, saved metadata, and promotion gates.
- Optional MLflow experiment logging; DVC stage and parameter definitions with private remote setup instructions.
- Fail-closed Flask model serving, health/readiness/model-info/metrics, input validation, batch prediction, and delayed label receipt.
- A frontend driven by API data, automated tests/CI, Docker, Render readiness configuration, and retraining entry point.

## Remaining blockers and limits

- The original labeled CSV is absent, so there are no real model metrics and no trained production artifact in this workspace.
- No DVC remote or MLflow registry backend was configured; private storage credentials are intentionally not included.
- Monitoring counters are process-local. The feedback endpoint stores labels locally but does not yet reconcile labels against stored transaction predictions.
- Drift detection needs a trusted, versioned reference dataset and durable telemetry store; it is documented as unavailable rather than emitting fabricated drift results.
- No Render deployment or Docker daemon validation was available in this pass. CI is configured to perform a Docker build.

## Implementation order

1. Correct data validation, splits, and preprocessing leakage.
2. Add metrics, artifact metadata, experiment tracking, and promotion gates.
3. Replace demo-fallback serving with schema-checked API endpoints.
4. Connect the frontend to live endpoints and remove static performance figures.
5. Add tests, CI, DVC/MLflow configuration, Docker, Render health checks, and documentation.

## Verification record

- `python -m pytest -q`: 16 passed.
- `python -m compileall -q app.py train_model.py retrain.py tests`: completed successfully.
- Local Ruff invocation: unavailable (`ruff` is not installed in the active interpreter). GitHub Actions installs Ruff before running the check.
- Real dataset training, real metrics, Docker image build, DVC remote execution, and Render deployment remain unverified because their dataset/infrastructure is not present here.
