"""Operating point selection and untouched-test evaluation."""

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def select_threshold(y: np.ndarray, scores: np.ndarray, recall_target: float) -> dict:
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if not 0 < recall_target <= 1:
        raise ValueError("Recall target must be in (0, 1].")
    if y.shape != scores.shape or set(y) != {0, 1}:
        raise ValueError("Threshold selection requires aligned arrays containing both classes.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Threshold selection requires finite probabilities in [0,1].")
    precision, recall, thresholds = precision_recall_curve(y, scores, drop_intermediate=False)
    candidates = [
        (float(p), float(r), float(t))
        for p, r, t in zip(precision[:-1], recall[:-1], thresholds, strict=True)
        if r >= recall_target
    ]
    # Explicit all-positive boundary; the no-positive boundary has recall zero and is infeasible.
    candidates.append((float(y.mean()), 1.0, 0.0))
    p, r, threshold = max(candidates)  # precision, then recall, then threshold
    return {
        "value": threshold,
        "operator": ">=",
        "score_space": "calibrated_source_probability",
        "recall_target": recall_target,
        "selection_precision": p,
        "selection_recall": r,
        "selection_partition": "threshold",
        "all_positive": bool(np.all(scores >= threshold)),
    }


def prior_adjust(probability, source_prior: float, target_prior: float):
    p = np.asarray(probability, dtype=float)
    if not 0 < source_prior < 1 or not 0 < target_prior < 1:
        raise ValueError("Both priors must be strictly between zero and one.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Scores must be finite probabilities.")
    # Exact endpoints remain 0 and 1; logit handles them as signed infinity.
    return expit(logit(p) + logit(target_prior) - logit(source_prior))


def evaluate(y, p, threshold: float) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "rows": len(y),
        "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
        "positive_fraction": float(y.mean()),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": classification_report(y, pred, output_dict=True, zero_division=0),
    }


def curves(y, p) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    bins = np.minimum((np.asarray(p) * 10).astype(int), 9)
    reliability = [
        {
            "bin": i,
            "count": int((bins == i).sum()),
            "mean_score": float(np.mean(p[bins == i])),
            "positive_fraction": float(np.mean(y[bins == i])),
        }
        for i in range(10)
        if np.any(bins == i)
    ]
    return {
        "partition": "test",
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"recall": recall.tolist(), "precision": precision.tolist()},
        "reliability": reliability,
    }


def subgroup_metrics(frame, y, scores, threshold) -> dict:
    result = {}
    for name in ["Sex", "Age"]:
        result[name] = []
        for code in sorted(frame[name].dropna().unique()):
            mask = frame[name].to_numpy() == code
            truth, pred = y[mask], scores[mask] >= threshold
            positives = int(truth.sum())
            predicted = int(pred.sum())
            result[name].append(
                {
                    "code": int(code),
                    "n": int(mask.sum()),
                    "positive_support": positives,
                    "recall": float(recall_score(truth, pred)) if positives else None,
                    "precision": float(precision_score(truth, pred)) if predicted else None,
                    "small_sample": bool(mask.sum() < 100 or positives < 30),
                }
            )
    return result


def cluster_bootstrap(y, scores, groups, threshold, seed, repeats=300) -> dict:
    """Resample feature-profile clusters; intervals do not model the BRFSS survey design."""
    _, ids = np.unique(groups, return_inverse=True)
    pred = scores >= threshold
    size = ids.max() + 1
    tp = np.bincount(ids, weights=(pred & (y == 1)), minlength=size)
    pos = np.bincount(ids, weights=(y == 1), minlength=size)
    pp = np.bincount(ids, weights=pred, minlength=size)
    rng = np.random.default_rng(seed)
    recall_samples, precision_samples = [], []
    for _ in range(repeats):
        pick = rng.integers(0, size, size=size)
        if pos[pick].sum():
            recall_samples.append(tp[pick].sum() / pos[pick].sum())
        if pp[pick].sum():
            precision_samples.append(tp[pick].sum() / pp[pick].sum())

    def interval(samples):
        return np.quantile(samples, [0.025, 0.975]).tolist() if samples else None

    return {
        "method": "profile-cluster percentile bootstrap; unweighted, not survey-design inference",
        "repeats": repeats,
        "seed": seed,
        "recall": interval(recall_samples),
        "precision": interval(precision_samples),
        "valid_recall_resamples": len(recall_samples),
        "valid_precision_resamples": len(precision_samples),
    }
