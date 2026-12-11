# Diabetes Prediction · Research Studio

A complete Python 3.11 + FastAPI + React 18 application for **historical survey classification**, with reproducible Random Forest training, calibrated source-dataset scores, a saved decision threshold, and per-profile Tree SHAP explanations.

The delivered archive includes a real trained model under `artifacts/brfss-2015-rf-1.0.0/`. It does **not** include the CSV. Models, data, environments and dependencies are excluded from Git and Docker build contexts. The trained artifacts can be mounted read-only into Docker or loaded locally. A source-only clone must be trained first or supplied with a trusted artifact bundle.

> Educational research tool. This score reflects patterns in historical survey data; it is not a diagnosis or a validated estimate of your future diabetes risk.

## What is implemented

- EDA checks, missing-value handling, duplicate/conflicting-profile analysis and immutable grouped splits.
- Multi-metric, group-aware RandomizedSearchCV; precision, recall, F1, ROC-AUC and average precision; DummyClassifier baseline.
- Independent sigmoid/Platt calibration (isotonic selectable before training), precision-maximizing threshold selection with recall ≥ a configurable target, and untouched test evaluation.
- Versioned, hash-checked model, base model, fitted scaler/imputer, feature schema, baselines, metrics, subgroup analysis, confusion matrix, ROC/PR/reliability curves and EDA figure.
- FastAPI strict Pydantic inputs, OpenAPI, CORS, request-size limits, concurrency backpressure, sanitized errors, privacy-safe structured logs and local SHAP.
- Responsive metadata-driven survey, gauge, diverging contribution bars, numeric comparisons, accessible data tables, sample/reset actions, errors, loading and stale-result protection.
- Docker, Compose, hashed Python dependency locks, exact npm pins, VS Code tasks/debugging, Make targets, Windows instructions and GitHub Actions.

## Quick start — included trained bundle

Requirements: Python **3.11**, Node **24 LTS**, npm. Run from this repository directory.

Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.lock.txt
npm ci --prefix frontend
cp .env.example .env
python -m scripts.smoke
python scripts/dev.py
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.lock.txt
npm ci --prefix frontend
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m scripts.smoke
.\.venv\Scripts\python.exe scripts\dev.py
```

Activation is optional on Windows: the explicit interpreter paths avoid PowerShell execution-policy changes. Open **http://localhost:5173**. Direct API docs: **http://127.0.0.1:8000/docs**. Stop both services with Ctrl+C. The launcher resolves paths independently of your working directory. `python scripts/dev.py --frontend-port 5174 --backend-port 8001` changes ports.

All health answers start blank. “Load sample profile” explicitly loads illustrative values; “Calculate score” submits them to the real model. No account, browser storage, patient database or input/output logging is used. Responses are kept in React memory until reset, navigation or page closure; the server processes them transiently. Browser/network infrastructure may have its own policies.

## Obtain and verify the CSV

Download **`diabetes_binary_5050split_health_indicators_BRFSS2015.csv`** from [Alex Teboul's Diabetes Health Indicators collection](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset). Extract that single CSV into `data/`. Do not use the three-class `Diabetes_012` file unchanged. No Kaggle credentials belong in this repository.

The exact snapshot used here has:

| Property | Value |
|---|---|
| SHA-256 | `873128ba0264d66a8b09bb6158f21fd4bedc10459d1ed5ecad3b94167a9539b4` |
| Bytes | 6,347,570 |
| Rows / inputs | 70,692 / 21 |
| Class counts | 35,346 / 35,346 |
| Missing values | 0 |
| Unique feature profiles | 68,649 |
| Extra exact duplicate rows | 1,635 |
| Mixed-label profiles | 408 |

Verify on Windows with `Get-FileHash data\diabetes_binary_5050split_health_indicators_BRFSS2015.csv -Algorithm SHA256`; Linux/macOS can use `sha256sum` / `shasum -a 256`.

```bash
python -m scripts.audit_data --data-path data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv
```

The original Phase 1 schema/hash is preserved. The current build request authorizes extending that audit into training; it does **not** establish the unresolved clinical meaning of the CSV labels. See [DATA_CARD.md](DATA_CARD.md).

## Train or reproduce the delivered experiment

For this exact audited snapshot, reuse its frozen row assignments:

```bash
python -m ml.train \
  --data-path data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv \
  --split-manifest docs/phase1_split_manifest.json \
  --model rf --seed 42 --recall-target 0.80 \
  --candidates 8 --folds 3 --jobs 2 \
  --calibration sigmoid --artifacts-dir artifacts
```

PowerShell equivalent (one line):

```powershell
.\.venv\Scripts\python.exe -m ml.train --data-path data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv --split-manifest docs/phase1_split_manifest.json --model rf --seed 42 --recall-target 0.80 --candidates 8 --folds 3 --jobs 2 --calibration sigmoid --artifacts-dir artifacts
```

For another valid CSV snapshot, omit `--split-manifest` to create a new, recorded group-stratified 60/15/10/15 partition. A frozen manifest with the wrong hash, seed or schema is rejected. Full unbalanced binary CSV experiments are supported by the same contract; label results with that dataset's distribution and do not treat overlapping BRFSS records as external validation.

`--recall-target X` accepts `0 < X <= 1`. The established project default is **0.80**. `--calibration isotonic` requires at least 1,000 calibration rows. `--missing-policy error` rejects missing predictors; the default `impute` fits median BMI and modal category/day values **inside each training fold**. Missing targets, invalid codes, infinite values, entirely unobserved features and malformed columns are rejected. Missing values are never accepted as unanswered API questions.

The final scaler is retained because it was requested; Random Forest does not need standard scaling. Serve the **complete calibrated pipeline**, not the separately exported scaler. The API transforms raw inputs exactly once.

Search runs up to 64 candidates, 2–10 folds and 1–8 workers; default forest sizes are 120/240 trees with bounded depth. `--refit-metric` defaults to average precision. Recall and precision are reported for every candidate, then the independent threshold step applies the recall constraint. Candidate limits are **not** a wall-clock timeout. XGBoost is not required or implemented; this repository uses the requested Random Forest alternative.

Training writes a new immutable directory and atomically updates `artifacts/latest.json`. Existing versions are never overwritten. Select a particular version with `DIABETES_ARTIFACTS_DIR=artifacts/<version>`. Restart the backend after changing the model. Never load an untrusted joblib file: checksums detect corruption, not malicious replacement.

## How the result is produced

1. **Training: 42,418 rows.** Fit preprocessing, tune with 3 group-aware folds, refit the selected forest. Identical 21-feature profiles remain together, regardless of their labels.
2. **Calibration: 10,604 rows.** Freeze the pipeline and fit a sigmoid calibrator using only this partition.
3. **Threshold selection: 7,068 rows.** Maximize precision subject to recall ≥ 0.80. Ties prefer higher recall, then higher threshold. The chosen score threshold is **0.48204503987451847**; positive classification uses `score >= threshold`.
4. **Final test: 10,602 rows.** Evaluate the frozen pipeline and threshold. Never retune on this test set.
5. **Explanation.** Tree SHAP decomposes the **uncalibrated Random Forest positive-class probability**. Its expectation plus all 21 contributions must reconstruct that output. Contributions are not an additive explanation of the later sigmoid calibration. Charts display contributions multiplied by 100, in percentage points.

No target-population prior is configured. `adjusted_probability` remains null with a reason. `ml.evaluation.prior_adjust` implements and tests a prior-shift illustration for separately justified research use; it is not enabled in the API. Balanced-sample scores are not validated personal or Pakistani population risks.

## Observed real-data results

Model `brfss-2015-rf-1.0.0`, seed 42; 8 candidates × 3 folds. Selected forest: 120 trees, depth 12, minimum leaf size 15, `max_features=sqrt`, `class_weight=balanced`.

| Metric | Threshold-selection partition | Untouched test partition |
|---|---:|---:|
| Recall | 80.05% | **79.59%** |
| Precision | 73.52% | **72.82%** |
| Accuracy | — | 74.94% |
| F1 | — | 0.7605 |
| ROC-AUC | — | 0.8282 |
| Average precision | — | 0.8037 |
| Specificity | — | 70.29% |
| Brier score | — | 0.1685 |
| Log loss | — | 0.5074 |

**The 80% recall target was not achieved on the test partition.** The threshold remains unchanged. Test recall's 95% profile-cluster bootstrap interval is 78.46–80.81%; precision's is 71.83–74.04%. These intervals do not model the original BRFSS survey design. Test data is 50% positive by construction.

Confusion matrix: TN **3,726**, FP **1,575**, FN **1,082**, TP **4,219**. The source model is particularly weak on the youngest age bands; inspect the subgroup table in [MODEL_CARD.md](MODEL_CARD.md), not just the aggregate recall.

## Development and checks

```bash
python -m ruff check ml backend scripts
python -m ruff format --check ml backend scripts
python -m pytest --cov=ml --cov=backend/app
python -m pip check
npm --prefix frontend run lint
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
python -m scripts.smoke
```

On Windows replace `python` with `.\.venv\Scripts\python.exe` if not activated. Make equivalents: `make install`, `make audit`, `make train`, `make dev`, `make test`, `make lint`, `make build`, `make smoke`.

Tests train a small deterministic **synthetic** fixture in a temporary directory. They need no real data or Kaggle credentials. The checked-in frontend fixtures are labeled synthetic and used only in tests. See [docs/VALIDATION.md](docs/VALIDATION.md) for executed checks and environment limitations. VS Code: select the `.venv` Python interpreter, then choose **API: FastAPI**, **ML: train**, or the **Full stack dev** task.

## Containers

Docker Engine/Desktop with Compose v2 is required. First train as above, or retain the delivered `artifacts/` bundle. Containers never train during startup.

```bash
docker compose config --quiet
docker compose up --build -d
docker compose ps
docker compose logs backend
# http://localhost:8080
# http://localhost:8080/api/docs
docker compose down
```

The backend is non-root and not exposed on a host port. nginx serves the frontend and forwards `/api/` to FastAPI. Both containers have read-only root filesystems; models are mounted read-only. `/ready` drives startup ordering. The frontend binds host **127.0.0.1:8080** by default. Put an HTTPS reverse proxy on that port for an actual public deployment, choose your explicit origins, and apply your infrastructure's access/abuse controls. There is no app-level authentication or patient database. Do not expose the development server publicly.

Frontend `/api` routing is relative; the Vite development proxy target is `http://127.0.0.1:8000`. A custom `VITE_API_BASE_URL` is a **frontend build-time** setting; backend `DIABETES_*` values are **runtime** settings. `DIABETES_ROOT_PATH=/api` makes OpenAPI links work behind nginx. An empty root path supports direct API access during development.

## API and repository map

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness and artifact-loaded flag |
| `GET /ready` | Model and explanation readiness |
| `GET /version` | Version, timestamp, target semantics and evaluation |
| `GET /metadata` | All fields/options, baseline summaries, score/threshold definitions, model information |
| `POST /predict` | All 21 numeric inputs → score, classification, explanation and input echo |
| `GET /docs`, `/redoc`, `/openapi.json` | API documentation and schema |

The prediction body is a flat feature object. Generate one example with `python -c "import json; from ml.sample import SAMPLE_PROFILE; print(json.dumps(SAMPLE_PROFILE))"`. See [docs/API.md](docs/API.md) for contracts and error handling.

| Path | Contents |
|---|---|
| `ml/` | Feature contract, EDA/splits, tuning, evaluation, SHAP, artifact verification |
| `backend/app/` | FastAPI, Pydantic, configuration and service |
| `backend/tests/` | Validation, leakage, threshold, calibration artifacts, SHAP and API tests |
| `frontend/src/` | Typed API client, survey, results, charts and responsive styling |
| `frontend/tests/` | Component/client tests and synthetic fixtures |
| `scripts/` | Combined launcher, EDA and real-artifact smoke check |
| `docs/` | API/architecture, validation, frozen split manifest and data definitions |
| `artifacts/<version>/` | Included trained bundle; ignored by Git |
| `.github/workflows/`, `.vscode/` | CI and developer tooling |

## Troubleshooting

- **No model bundle:** preserve the supplied `artifacts` directory or run `python -m ml.train --data-path <CSV>`. Do not copy one model file without its matching bundle.
- **Dependency mismatch:** use Python 3.11 and `requirements.lock.txt`; regenerate artifacts after intentionally changing ML dependency versions.
- **Frozen manifest rejected:** compare the CSV SHA-256; use the matching snapshot or omit `--split-manifest` for a new recorded experiment.
- **422 response:** submit JSON numbers, all 21 fields, no extra fields and no booleans. Categories/day counts must be integers. Errors do not echo submitted values.
- **UI cannot connect:** check the backend startup log, artifact path, and `/ready`. Confirm API proxy ports. Incomplete fields never trigger a prediction.
- **503:** the inference concurrency limit was reached; retry after the server's `Retry-After` delay. nginx also rate-limits requests and can return 429.
- **Container readiness fails:** check `docker compose logs backend` and the read-only artifact mount. The server fails closed on missing/corrupt/incompatible artifacts.
- **Memory/CPU:** lower `--jobs` and `--candidates` during training. More API workers multiply model memory; measure before increasing them.

## Sources and interpretation

[CDC 2015 survey documentation](https://www.cdc.gov/brfss/annual_data/annual_2015.html), [publisher dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset), [publisher preprocessing notebook](https://www.kaggle.com/code/alexteboul/diabetes-health-indicators-dataset-notebook), [scikit-learn 1.8 calibration](https://scikit-learn.org/1.8/modules/generated/sklearn.calibration.CalibratedClassifierCV.html), [TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html). The CSV is a processed third-party derivative of CDC survey data; this project is not a CDC diagnostic product or endorsement.
