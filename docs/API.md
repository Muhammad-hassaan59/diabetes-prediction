# Architecture and API contract

The authoritative field definition is `ml/feature_spec.py`. It retains the original Phase 1 schema hash. Training exports it; FastAPI generates its Pydantic request from it; React creates controls from `/metadata`. No manually duplicated frontend feature list exists. The sample profile is a separately labeled illustration.

## Data responsibilities

| Component | Reads | Writes / responsibility |
|---|---|---|
| Validator | Numeric CSV | EDA, missingness/ranges, exact/mixed-label profiles |
| Splitter | Full raw feature vectors, labels | Group-disjoint row assignments; frozen file identity checks |
| Search | Training rows only | Fold-fitted imputation/scaling/forest; multi-metric CV |
| Calibrator | Calibration rows only | FrozenEstimator + sigmoid or isotonic mapping |
| Threshold selector | Threshold rows only | Maximum precision subject to recall goal |
| Evaluator | Frozen pipeline + test rows | Metrics, curves, confusion matrix, subgroups, uncertainty |
| API lifespan | Trusted artifact directory | Hash/contract/version checks, explainer warmup |
| Prediction service | One validated 21-field object | Calibrated score, saved-threshold class, base SHAP |
| React | Metadata + transient answers/result | Form and charts; no browser persistence |

Group identities represent equal survey answers, not verified respondent identities. No rows are deleted. Missingness patterns participate in raw profile grouping. Median/mode values are learned within the training folds; calibration/threshold/test rows never fit preprocessing. The model is an unweighted survey classifier, not a survey-weighted population prevalence model.

## Successful prediction

`POST /predict` accepts a flat object with exactly the named 21 inputs. `/openapi.json` contains generated types/ranges. All categories/day counts are strict integers; BMI accepts a finite JSON number. No names, patient IDs, addresses or medical-record uploads are accepted.

| Response field | Meaning |
|---|---|
| `request_id` | Server-generated UUID; also returned in `X-Request-ID` |
| `model_version` | Immutable bundle version |
| `prediction` | 0 or 1 using `probability >= threshold.value` |
| `prediction_label` | “Above model threshold” or “Below model threshold” |
| `base_probability` | Uncalibrated forest positive-class probability |
| `probability` | Calibrated score under the source-dataset reference distribution |
| `adjusted_probability` | Null; no justified population prior configured |
| `adjustment` | Unavailable status, reason and empirical calibration prior |
| `threshold` | Saved value, score space, operator, recall goal and selection metrics |
| `input` | Validated raw inputs, echoed only in the response |
| `explanation` | Base estimator/output identity, expectation, 21 signed contributions, top positive/negative features and additivity residual |
| `warnings` | Dataset/interpretation limitations |

SHAP is tree-path-dependent and uses training path counts already stored in each tree; no individual training/background rows are exposed in metadata. Contributions are probability points in JSON; multiply by 100 to display percentage points. The expected value is not the calibrated source prior, and the signed contributions do not sum to the calibrated output.

## Failures and privacy

| Status | Handling |
|---|---|
| 422 | `error.code=validation_error`; `fields` contain known field name, error type and fixed safe message. No raw values. |
| 413 | Body exceeds configured size, including bodies sent in chunks. |
| 503 | Inference capacity unavailable; `Retry-After: 2`. |
| 500 | Generic response with request ID. Exceptions/inputs are not serialized to clients. |
| 429 | nginx rate limit in Compose deployment. |

Structured logs contain only event, request ID, matched route template, status and duration. The supplied server command disables uvicorn access logging. nginx access logging is off; reverse-proxy operators must apply their own logging policy. CORS allows configured exact origins only, with credentials disabled. It is not authentication. The service performs no persistent user writes.

Frontend requests use abort controllers and monotonically increasing request IDs to ignore late responses after edits/reset. Editing marks an existing result stale. Required-field validation never maps an unanswered control to zero. Charts have explanatory text and table equivalents.

## Operations

Artifact loading is fail-closed. Verification covers required-file hashes, schema content/hash, feature order/width, labels, Python minor version, exact ML package versions, scaler parameters and equality of the fitted tree/preprocessing arrays used by the calibrated model and SHAP. The manifest cannot prove a bundle's origin: use a trusted path, never user-supplied joblib uploads.

Bundles are written to a temporary sibling directory and renamed after successful export; the latest pointer is replaced atomically. The server loads once and must restart to change versions. The backend has bounded inference concurrency and nginx request rate/size limits; production capacity and latency need measurement on the target hardware.

The container images are version-tagged, not digest-pinned. Registry tags and underlying OS security state should be reviewed when releasing. Python package locks include exact versions, distribution hashes and cross-platform dependency markers. No public deployment or healthcare integration is included.
