# Model card — brfss-2015-rf-1.0.0

## Intended use and release status

Engineering implementation for educational research into the processed CDC BRFSS 2015 survey. This is not a diagnostic device or a validated prediction of future disease. Positive labels are described as “positive class under the publisher’s binary recoding”; exact file-specific mapping remains unresolved. No prospective, external, current-population or Pakistan-specific validation has been performed.

The current build request authorizes training after Phase 1. It does not resolve that audit’s outcome-provenance warning. Core modeling controls and original feature-schema hash are retained. See DATA_CARD.md and docs/phase1_data_card.md for the discrepancy.

## Model and evaluation

RandomForestClassifier with 120 trees, maximum depth 12, minimum leaf size 15, sqrt feature sampling and balanced class weights. Training uses 8 reproducibly sampled candidates, 3 StratifiedGroupKFold folds and average-precision refitting. Precision, recall, F1, ROC-AUC and average precision are scored for every candidate. Training took approximately 47.9 seconds before plot/artifact export on the available runtime; this is an observation, not a hardware-independent SLA.

Missing BMI is imputed by the training median; other inputs by the training mode. StandardScaler is fitted inside each CV fold and exported for inspection. The complete fitted pipeline performs serving transformations exactly once. Scaling is not intrinsically required by the tree classifier.

Four profile-disjoint partitions retain all rows: 42,418 train; 10,604 calibration; 7,068 threshold; 10,602 test. Profile grouping excludes the target, so conflicting labels cannot leak an identical feature profile into different partitions. There are 68,649 unique profiles; matching profiles do not establish respondent identity.

Sigmoid calibration wraps a frozen pipeline and fits only on the calibration partition. Its empirical source prior is 0.49990569596378726. No target-population prior is set. Isotonic is an explicit preselected training option, not selected retrospectively on test scores.

The saved calibrated-source threshold is 0.48204503987451847, using >=. The threshold partition achieved recall 80.05% and precision 73.52% under the 80% recall goal. Test recall was 79.59%; the target was missed and the threshold was not changed. Evaluation uses a balanced held-out dataset, so precision and calibration do not establish population-level performance.

| Untouched-test metric | Observed value |
|---|---:|
| accuracy | 0.749387 |
| balanced_accuracy | 0.749387 |
| precision | 0.728167 |
| recall | 0.795888 |
| specificity | 0.702886 |
| f1 | 0.760523 |
| roc_auc | 0.828214 |
| average_precision | 0.803739 |
| brier_score | 0.168479 |
| log_loss | 0.507412 |

Confusion matrix (actual rows, predicted columns): [[3726, 1575], [1082, 4219]]. Test class counts are 5,301 negative and 5,301 positive. Baseline and uncalibrated-model comparisons are exported in metrics.json and are labeled with their own operating threshold of 0.5.

Uncertainty: 300 deterministic percentile bootstrap draws of feature-profile clusters, seed 42. Recall interval 78.46–80.81%; precision interval 71.83–74.04%. This resamples processed data clusters, not BRFSS sampling units/weights. These are performance intervals, not confidence intervals for an individual's score.

## Subgroups

These descriptive estimates reveal uneven performance. They do not establish fairness. “Small” marks fewer than 100 records or fewer than 30 actual positives; undefined precision appears as “undefined”. Age/sex use the original source encoding. Removing demographic fields alone would not remove correlated proxies.

| Group | Category | Test n | Actual positives | Recall | Precision | Small sample |
|---|---|---:|---:|---:|---:|---|
| Sex | Female | 5697 | 2734 | 81.27% | 73.80% | No |
| Sex | Male | 4905 | 2567 | 77.80% | 71.76% | No |
| Age | 18–24 | 149 | 7 | 0.00% | undefined | Yes |
| Age | 25–29 | 194 | 21 | 38.10% | 53.33% | Yes |
| Age | 30–34 | 317 | 50 | 30.00% | 60.00% | No |
| Age | 35–39 | 394 | 83 | 43.37% | 63.16% | No |
| Age | 40–44 | 556 | 153 | 60.13% | 64.34% | No |
| Age | 45–49 | 692 | 264 | 61.36% | 73.30% | No |
| Age | 50–54 | 1038 | 458 | 76.64% | 72.67% | No |
| Age | 55–59 | 1308 | 657 | 80.82% | 73.65% | No |
| Age | 60–64 | 1490 | 818 | 83.01% | 72.62% | No |
| Age | 65–69 | 1646 | 1008 | 84.82% | 74.15% | No |
| Age | 70–74 | 1219 | 796 | 83.67% | 75.77% | No |
| Age | 75–79 | 769 | 489 | 84.25% | 73.05% | No |
| Age | 80+ | 830 | 497 | 82.90% | 68.90% | No |

The 18–24 band contained only seven positives and had zero recall; its precision is undefined because no positive classifications were made. The 25–29 band also has limited positive support. These limitations make aggregate metrics insufficient for real-world use.

## Explanation and limitations

Tree SHAP uses the uncalibrated forest, positive class 1, tree-path-dependent expectations and probability units. Expected value plus all signed contributions must reproduce the forest output within tolerance. Global importance is mean absolute SHAP on a fixed 128-row training sample. It is not test-set feature selection. The tree-path background is encoded in the fitted model; no individual survey records are served by metadata.

Local contributions describe associations learned by the model, not causation. Correlated variables affect attribution. Source-coded Sex, Age, Income and Education can create direct/proxy effects. Historical US income bands remain in USD/year and are not converted to Pakistani rupees. No validated performance is asserted for populations outside the processed survey.

The source data is cross-sectional, self-reported and from 2015. It cannot establish a future-onset horizon. The processed CSV lacks the original survey-design variables needed for design-based national inference. The original publisher description and notebook recoding disagree; numerical counts alone cannot authenticate target semantics.

Prior-shift adjustment is an off-by-default research helper. It assumes stable class-conditional feature distributions and adequate calibration and cannot solve temporal/geographic/measurement shift. Do not interpret balanced-source scores as individual clinical probabilities.

## Versioning and validation

Artifact manifest includes exact ML dependency versions, Python minor version, schema hash and file hashes. Model metadata includes dataset hash, search parameters, seed, calibration/threshold semantics and creation timestamp. The original training occurred before a Git commit existed, so code_revision is null; the delivered source and validation report identify the implementation. Test labels never select hyperparameters, calibration method or threshold.

See docs/VALIDATION.md for actual software checks and unverified Docker/browser steps. Production engineering controls do not confer clinical validation.
