"""python -m ml.train --data-path <BRFSS CSV>; no training occurs at API startup."""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.artifacts import dependencies, seal_bundle, write_json
from ml.data import audit, file_sha256, partition, profile_groups, read_data, training_baselines
from ml.evaluation import cluster_bootstrap, curves, evaluate, select_threshold, subgroup_metrics
from ml.explain import Explainer
from ml.feature_spec import FEATURE_NAMES, SPEC, TARGET, export_schema, schema_hash

matplotlib.use("Agg")


def make_pipeline(seed=42, trees=120):
    # One transformer per feature preserves the contract's exact order.
    imputer = ColumnTransformer(
        [
            (
                f"impute_{name}",
                SimpleImputer(
                    strategy="median" if name == "BMI" else "most_frequent",
                    keep_empty_features=True,
                ),
                [name],
            )
            for name in FEATURE_NAMES
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("imputer", imputer),
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=trees, random_state=seed, n_jobs=1)),
        ]
    )


def plot_reports(directory, curve_data, metrics, report):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(curve_data["roc"]["fpr"], curve_data["roc"]["tpr"], color="#087f75")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="Test ROC")
    axes[1].plot(curve_data["pr"]["recall"], curve_data["pr"]["precision"], color="#087f75")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Test precision–recall")
    bins = curve_data["reliability"]
    axes[2].plot([0, 1], [0, 1], "--", color="gray")
    axes[2].plot(
        [x["mean_score"] for x in bins],
        [x["positive_fraction"] for x in bins],
        "o-",
        color="#087f75",
    )
    for x in bins:
        axes[2].annotate(str(x["count"]), (x["mean_score"], x["positive_fraction"]), fontsize=7)
    axes[2].set(
        xlabel="Mean calibrated score",
        ylabel="Observed positive fraction",
        title="Test reliability (bin counts)",
    )
    fig.tight_layout()
    fig.savefig(directory / "curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    matrix = np.array(metrics["confusion_matrix"])
    ax.imshow(matrix, cmap="BuGn")
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=18,
                color="white" if matrix[i, j] > matrix.max() * 0.55 else "#173d30",
            )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xlabel="Predicted class",
        ylabel="Observed class",
        title="Frozen test confusion matrix",
    )
    fig.tight_layout()
    fig.savefig(directory / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    names = FEATURE_NAMES + [TARGET]
    correlations = np.array(
        [[report["correlation"][a][b] for b in names] for a in names], dtype=float
    )
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set(
        xticks=np.arange(len(names)),
        yticks=np.arange(len(names)),
        xticklabels=names,
        yticklabels=names,
        title="Descriptive full-file correlation; not used for selection",
    )
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    plt.setp(ax.get_yticklabels(), fontsize=7)
    fig.tight_layout()
    fig.savefig(directory / "eda_correlation.png", dpi=140)
    plt.close(fig)


def train(
    data_path: Path,
    artifacts_dir: Path,
    recall_target=0.80,
    seed=42,
    candidates=8,
    folds=3,
    jobs=2,
    calibration="sigmoid",
    missing_policy="impute",
    split_manifest=None,
    version=None,
    fixture=False,
    refit_metric="average_precision",
    trees=None,
):
    started = time.monotonic()
    if (
        not 0 < recall_target <= 1
        or not 1 <= candidates <= 64
        or not 2 <= folds <= 10
        or not 1 <= jobs <= 8
    ):
        raise ValueError("Invalid recall/search budget: candidates 1–64, folds 2–10, jobs 1–8.")
    if calibration not in {"sigmoid", "isotonic"}:
        raise ValueError("Choose sigmoid or isotonic before evaluation.")
    if refit_metric not in {"average_precision", "recall", "precision", "f1", "roc_auc"}:
        raise ValueError("Invalid refit metric.")
    frame = read_data(data_path, missing_policy)
    digest = file_sha256(data_path)
    report = audit(frame, digest)
    parts, split_info = partition(frame, digest, seed, split_manifest)
    x, y = frame[FEATURE_NAMES], frame[TARGET].to_numpy(dtype=int)
    groups = profile_groups(frame)
    tr, ca, th, te = [parts[k] for k in ["train", "calibration", "threshold", "test"]]
    if x.iloc[tr].isna().all().any():
        raise ValueError(
            "A training feature is entirely missing; cannot estimate its imputation value."
        )
    if calibration == "isotonic" and len(ca) < 1000:
        raise ValueError(
            "Isotonic calibration requires at least 1,000 calibration rows in this project."
        )
    cv = list(
        StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed).split(
            x.iloc[tr], y[tr], groups[tr]
        )
    )
    for fit, valid in cv:
        if (
            set(groups[tr][fit]) & set(groups[tr][valid])
            or set(y[tr][valid]) != {0, 1}
            or set(y[tr][fit]) != {0, 1}
        ):
            raise ValueError("Invalid grouped CV split; reduce folds or supply more data.")
        if x.iloc[tr[fit]].isna().all().any():
            raise ValueError("A CV training fold has an entirely missing feature.")
    scoring = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }
    space = {
        "classifier__n_estimators": [trees] if trees else [120, 240],
        "classifier__max_depth": [8, 12, 18],
        "classifier__min_samples_leaf": [5, 15, 40],
        "classifier__max_features": ["sqrt", 0.7],
        "classifier__class_weight": [None, "balanced"],
    }
    print(
        json.dumps({"stage": "tuning", "rows": len(tr), "candidates": candidates, "folds": folds}),
        flush=True,
    )
    search = RandomizedSearchCV(
        make_pipeline(seed),
        space,
        n_iter=candidates,
        scoring=scoring,
        refit=refit_metric,
        cv=cv,
        random_state=seed,
        n_jobs=jobs,
        pre_dispatch=jobs,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(x.iloc[tr], y[tr])
    base = search.best_estimator_
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method=calibration, ensemble=False)
    calibrated.fit(x.iloc[ca], y[ca])
    threshold = select_threshold(y[th], calibrated.predict_proba(x.iloc[th])[:, 1], recall_target)
    # From this line onward, no fitting or selection uses any held-out results.
    p = calibrated.predict_proba(x.iloc[te])[:, 1]
    test_metrics = evaluate(y[te], p, threshold["value"])
    test_metrics["recall_target_met"] = test_metrics["recall"] >= recall_target
    test_metrics["intervals_95"] = cluster_bootstrap(y[te], p, groups[te], threshold["value"], seed)
    test_metrics["subgroups"] = subgroup_metrics(x.iloc[te], y[te], p, threshold["value"])
    dummy = DummyClassifier(strategy="prior").fit(x.iloc[tr], y[tr])
    metrics = {
        "partition": "test",
        "score_space": "calibrated_source_probability",
        "evaluation_population": "Unweighted held-out records from the supplied processed BRFSS 2015 CSV",
        "model": test_metrics,
        "dummy_at_0_5": evaluate(y[te], dummy.predict_proba(x.iloc[te])[:, 1], 0.5),
        "uncalibrated_base_at_0_5": evaluate(y[te], base.predict_proba(x.iloc[te])[:, 1], 0.5),
    }
    explainer = Explainer(base)
    sample_idx = np.random.default_rng(seed).choice(tr, size=min(128, len(tr)), replace=False)
    contributions, _, _ = explainer.explain(x.iloc[sample_idx])
    importance = {
        "method": "mean absolute Tree SHAP",
        "partition": "train",
        "sample_size": len(sample_idx),
        "seed": seed,
        "output_space": "base_probability",
        "feature_names": FEATURE_NAMES,
        "values": np.abs(contributions).mean(axis=0).tolist(),
        "feature_perturbation": "tree_path_dependent; background encoded in fitted trees",
    }
    version = version or ("fixture-" if fixture else "brfss-") + datetime.now(UTC).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,100}", version):
        raise ValueError("Version must be a safe directory name.")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    output = artifacts_dir / version
    if output.exists():
        raise FileExistsError("Immutable model version already exists; choose a new version.")
    stage = Path(tempfile.mkdtemp(prefix=".building-", dir=artifacts_dir))
    try:
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            revision = None
        metadata = {
            "model_version": version,
            "created_at": datetime.now(UTC).isoformat(),
            "service_version": "1.0.0",
            "schema_sha256": schema_hash(),
            "dataset_sha256": digest,
            "code_revision": revision,
            "python": platform.python_version(),
            "dependencies": dependencies(),
            "fixture": fixture,
            "seed": seed,
            "target": SPEC["target"],
            "threshold": threshold,
            "calibration": {
                "method": calibration,
                "partition": "calibration",
                "source_prior": float(y[ca].mean()),
                "target_prior": None,
            },
            "preprocessing": {
                "missing_policy": missing_policy,
                "BMI": "training median",
                "other_features": "training mode",
                "scaler": "StandardScaler; unnecessary for trees but retained by requirement",
                "serving": "raw ordered inputs; complete pipeline transforms exactly once",
            },
            "search": {
                "candidates": candidates,
                "completed_candidates": len(search.cv_results_["params"]),
                "folds": folds,
                "jobs": jobs,
                "refit_metric": refit_metric,
                "space": space,
                "best_params": search.best_params_,
                "best_cv_score": float(search.best_score_),
            },
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "limitations": [
                "Educational research tool; not a diagnosis or a validated future-risk estimate.",
                "Publisher target recoding is not authenticated for this CSV; positive class remains provisional.",
                "Scores and precision refer to the source dataset, not population prevalence.",
                "Historical US survey data does not establish applicability to current or Pakistani users.",
                "Recall target is a threshold-selection goal, not a guarantee on new data.",
                "SHAP explains the uncalibrated forest probability; associations are not causal.",
            ],
        }
        joblib.dump(calibrated, stage / "model.joblib", compress=3)
        joblib.dump(base, stage / "base_model.joblib", compress=3)
        joblib.dump(base.named_steps["scaler"], stage / "scaler.joblib", compress=3)
        joblib.dump(base.named_steps["imputer"], stage / "imputer.joblib", compress=3)
        export_schema(stage)
        for name, value in {
            "model_metadata.json": metadata,
            "baselines.json": training_baselines(frame.iloc[tr]),
            "global_feature_importance.json": importance,
            "metrics.json": metrics,
            "data_report.json": report,
            "split_manifest.json": split_info,
            "confusion_matrix.json": {
                "partition": "test",
                "axes": ["actual", "predicted"],
                "labels": [0, 1],
                "values": test_metrics["confusion_matrix"],
            },
            "curves.json": curves(y[te], p),
            "cv_results.json": [
                {
                    "params": params,
                    **{
                        f"mean_{metric}": float(search.cv_results_[f"mean_test_{metric}"][i])
                        for metric in scoring
                    },
                    **{
                        f"std_{metric}": float(search.cv_results_[f"std_test_{metric}"][i])
                        for metric in scoring
                    },
                }
                for i, params in enumerate(search.cv_results_["params"])
            ],
        }.items():
            write_json(stage / name, value)
        if not fixture:
            plot_reports(stage, curves(y[te], p), test_metrics, report)
        seal_bundle(stage)
        stage.rename(output)
        pointer = artifacts_dir / f".latest-{version}.json"
        write_json(pointer, {"version": version})
        os.replace(pointer, artifacts_dir / "latest.json")
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(
        json.dumps(
            {
                "stage": "complete",
                "version": version,
                "test_recall": test_metrics["recall"],
                "test_precision": test_metrics["precision"],
                "artifacts": str(output),
            }
        ),
        flush=True,
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", choices=["rf"], default="rf")
    parser.add_argument("--recall-target", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--calibration", choices=["sigmoid", "isotonic"], default="sigmoid")
    parser.add_argument("--missing-policy", choices=["impute", "error"], default="impute")
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--version")
    parser.add_argument(
        "--refit-metric",
        default="average_precision",
        choices=["average_precision", "precision", "recall", "f1", "roc_auc"],
    )
    args = vars(parser.parse_args())
    args.pop("model")
    train(**args)


if __name__ == "__main__":
    main()
