# Validation and release notes

Delivery completed 1 November 2026 (Asia/Karachi). Real-data training and the initial verification runs were performed on 31 October 2026. This report separates observed checks from unexecuted deployment steps.

## Executed checks

| Check | Observed outcome |
|---|---|
| Real CSV identity and EDA | 70,692 rows; audited SHA-256 matches; 21 inputs; no missing values |
| Frozen split validation | Exact earlier row assignments retained; rows exhaustive/disjoint; feature profiles disjoint |
| Real Random Forest training | 8 randomized candidates × 3 grouped CV folds; seed 42; fitted on 42,418 training rows |
| Calibration and threshold | Sigmoid calibration on 10,604 separate rows; threshold selected on 7,068 separate rows |
| Real final evaluation | 10,602 untouched test rows; recall 79.59%, precision 72.82%; test recall below the 80% selection target |
| Python unit/integration tests | **55 passed** on Python 3.11.17; over 85% combined ML/API coverage |
| Alternative calibration | Isotonic training/serialization/inference passed with a separately labeled synthetic fixture |
| Frontend unit/component/client tests | **14 passed**; synthetic fixtures only |
| Python lint and formatting | Ruff checks passed |
| Frontend lint and types | ESLint and TypeScript checks passed |
| Frontend production build | Vite production bundle built successfully |
| Clean Python installation | A separate Python 3.11 environment installed the exported requirements with distribution-hash verification |
| Real-artifact API smoke | Ready 200; prediction 200 with all 21 contributions/additivity check; malformed input 422 |
| Dependency consistency | `pip check` passed |
| Static configuration | Compose YAML, CI YAML and VS Code JSON parsed; expected read-only mounts/readiness dependency verified |
| Representative text contrast | Body 10.95:1, field help 5.30:1, primary button 7.56:1, research notice 5.43:1; this is not a complete accessibility audit |
| Exported plots | ROC/PR/reliability and confusion-matrix images inspected; matrix text contrast corrected during pre-release QA |

The Python tests cover contract boundaries for all 21 fields, rejected coercions/nonfinite values, grouped partition/CV isolation, fold-fitted preprocessing, missingness, threshold ties/boundaries, prior-shift math, degenerate bootstrap behavior, artifact corruption/version/base-model mismatch, installed SHAP output/adapters/additivity, endpoints, CORS, safe error/log content, request limits and inference backpressure. No Kaggle download is required for CI.

Frontend tests cover blank defaults, every metadata-derived group/field, required answers, numeric serialization, invalid ranges, sample/reset behavior, loading/duplicate requests, network/server failures, retry, stale results/late responses, keyboard activation, score-space labels, charts' text equivalents and absent adjusted scores.

## Dependency checks

Python runtime dependencies were scanned using `pip-audit`. The npm lock was scanned with `npm audit`, including development dependencies. The recorded machine-readable results are included under `reports/` in the release archive. The npm scan initially identified the development toolchain's minimatch advisory GHSA-g3hv-75wg-m249; an explicit `minimatch: 11.0.1` override resolved it, and lint/tests/build were rerun. Audit output is a point-in-time check, not a guarantee against unknown or future vulnerabilities.

Python dependencies are declared in `pyproject.toml`, resolved in `uv.lock` for Python >=3.11,<3.12, and exported to hashed runtime/development requirement files. Windows-only dependencies have platform markers. Node dependencies are exact and captured in `frontend/package-lock.json`. To intentionally regenerate Python locks with uv:

```bash
uv lock
uv export --frozen --no-dev --no-emit-project --output-file requirements.lock.txt
uv export --frozen --extra dev --no-emit-project --output-file requirements-dev.lock.txt
```

After dependency upgrades, retrain/validate model artifacts before serving; the loader enforces exact versions of the ML compatibility packages.

## Not executed here

- **Docker build/startup:** Docker Engine/CLI is unavailable in this workspace. YAML validation is not a container integration test. Execute `docker compose up --build -d`, inspect readiness and test `/api/predict` on a Docker-capable machine. CI includes Docker configuration/build checks but has not been run on GitHub during this task.
- **Browser visual/end-to-end inspection:** the managed preview daemon could not access the installed Python environment and exited with `No module named uvicorn`. The development launcher accepts its required port flags; the remaining issue is preview-environment availability. No browser screenshot or browser pass is claimed. Start `python scripts/dev.py` locally and inspect the form/results at phone, tablet and desktop widths.
- **Windows runtime:** PowerShell commands and cross-platform dependency markers are supplied, but this execution environment is Linux. No Windows installation/run is claimed.
- **Public hosting, HTTPS configuration and load testing:** not performed. Compose is loopback-bound by default. Measure target-host capacity and configure HTTPS/access policy before external use.
- **Clinical/external validation:** not performed; the publisher's file-specific target recoding remains unresolved. The tool is educational research software.

## Deliberate scope choices

Random Forest implements the requested tree-based alternative; no XGBoost dependency or adapter is included. The original feature contract and group names are preserved. The recall target is configurable and defaults to the existing project's 0.80. Training now supports fold-fitted missing-value imputation because the new request explicitly asks for it; strict rejection remains available. All API/form inputs remain required.

The population prior is unset. A tested prior-shift helper exists, but no adjusted score is exposed as a clinical risk estimate. Per-user results are per submitted profile; no identity, account system or patient database is introduced.

The archived trained bundle lets the application run without distributing the CSV. A source-only clone needs the publisher CSV and a training step or a trusted artifact bundle. Git and Docker build contexts exclude real model/data files; Compose mounts artifacts explicitly.
