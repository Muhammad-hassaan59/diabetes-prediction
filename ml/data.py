"""Validation and partitions; identical profiles never cross any boundary."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ml.feature_spec import FEATURE_NAMES, FEATURES, TARGET, schema_hash


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_frame(frame: pd.DataFrame, missing_policy: str = "impute") -> pd.DataFrame:
    expected = [TARGET, *FEATURE_NAMES]
    if len(frame.columns) != len(expected) or set(frame.columns) != set(expected):
        raise ValueError(f"CSV must contain exactly {expected}; columns cannot be duplicated.")
    if len(frame) < 100:
        raise ValueError("At least 100 rows are required for disjoint training and evaluation.")
    if missing_policy not in {"impute", "error"}:
        raise ValueError("missing_policy must be impute or error")
    frame = frame[expected].copy()
    for feature in [{"name": TARGET, "minimum": 0, "maximum": 1, "dtype": "integer"}, *FEATURES]:
        name = feature["name"]
        try:
            values = pd.to_numeric(frame[name], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name}: use numeric survey encodings, not strings.") from exc
        if np.isinf(values).any():
            raise ValueError(f"{name}: infinite values are forbidden.")
        if values.isna().any() and (name == TARGET or missing_policy == "error"):
            raise ValueError(f"{name}: missing values are forbidden under the selected policy.")
        valid = values.dropna()
        if valid.empty:
            raise ValueError(f"{name}: entirely missing columns cannot be learned.")
        if not valid.between(feature["minimum"], feature["maximum"]).all():
            raise ValueError(
                f"{name}: expected values in [{feature['minimum']}, {feature['maximum']}]."
            )
        if feature["dtype"] == "integer" and (valid % 1 != 0).any():
            raise ValueError(f"{name}: fractional survey categories or day counts are invalid.")
        frame[name] = values
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("Both target classes 0 and 1 must be present.")
    return frame


def read_data(path: Path, missing_policy: str = "impute") -> pd.DataFrame:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream))
    if len(header) != len(set(header)):
        raise ValueError("CSV header contains duplicate columns.")
    return validate_frame(pd.read_csv(path), missing_policy)


def profile_groups(frame: pd.DataFrame) -> np.ndarray:
    # Exact grouping includes the missingness pattern, excludes the outcome.
    return frame.groupby(FEATURE_NAMES, dropna=False, sort=False).ngroup().to_numpy()


def audit(frame: pd.DataFrame, dataset_sha256: str) -> dict:
    groups = profile_groups(frame)
    grouped = frame[TARGET].groupby(groups)
    counts = grouped.size()
    return {
        "dataset_sha256": dataset_sha256,
        "rows": len(frame),
        "feature_count": len(FEATURE_NAMES),
        "class_counts": {str(int(k)): int(v) for k, v in frame[TARGET].value_counts().items()},
        "positive_fraction": float(frame[TARGET].mean()),
        "missingness": {k: int(v) for k, v in frame.isna().sum().items()},
        "unique_profiles": len(counts),
        "repeated_profiles": int((counts > 1).sum()),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "mixed_label_profiles": int((grouped.nunique() > 1).sum()),
        "largest_profile": int(counts.max()),
        "rows_removed": 0,
        "summary": json.loads(frame.describe().to_json()),
        "correlation": json.loads(frame.corr().to_json()),
        "mapping_status": "publisher_preprocessing_not_yet_verified",
    }


def check_partitions(parts: dict, y: np.ndarray, groups: np.ndarray) -> None:
    if set(parts) != {"train", "calibration", "threshold", "test"}:
        raise ValueError("Four partitions are required: train/calibration/threshold/test.")
    indices = np.concatenate(list(parts.values()))
    if not np.array_equal(np.sort(indices), np.arange(len(y))):
        raise ValueError("Partitions must be disjoint and exhaustive, with valid row indices.")
    seen: set[int] = set()
    for name, idx in parts.items():
        if set(y[idx]) != {0, 1}:
            raise ValueError(f"Partition {name} needs both target classes.")
        group_set = set(groups[idx])
        if seen & group_set:
            raise ValueError("Identical feature profiles cross data partitions.")
        seen.update(group_set)


def partition(
    frame: pd.DataFrame, dataset_hash: str, seed: int, manifest: Path | None = None
) -> tuple[dict, dict]:
    y = frame[TARGET].to_numpy(dtype=int)
    groups = profile_groups(frame)
    if manifest:
        saved = json.loads(manifest.read_text())
        if saved["dataset_sha256"] != dataset_hash or saved["feature_names"] != FEATURE_NAMES:
            raise ValueError("Frozen split manifest does not match this dataset/feature order.")
        if saved["seed"] != seed or saved["schema_sha256"] != schema_hash():
            raise ValueError("Frozen split manifest does not match the seed/schema hash.")
        parts = {k: np.asarray(v, dtype=int) for k, v in saved["methods"]["grouped"].items()}
    else:
        # 12/3/2/3 group-stratified folds yield approximately 60/15/10/15%.
        if min(np.bincount(y)) < 20:
            raise ValueError("Need at least 20 rows per class for the 20-fold partition policy.")
        splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
        folds = [valid for _, valid in splitter.split(frame[FEATURE_NAMES], y, groups)]
        parts = {
            "train": np.concatenate(folds[:12]),
            "calibration": np.concatenate(folds[12:15]),
            "threshold": np.concatenate(folds[15:17]),
            "test": np.concatenate(folds[17:]),
        }
    check_partitions(parts, y, groups)
    info = {
        "dataset_sha256": dataset_hash,
        "seed": seed,
        "schema_sha256": schema_hash(),
        "feature_names": FEATURE_NAMES,
        "row_count": len(frame),
        "methods": {"grouped": {k: v.tolist() for k, v in parts.items()}},
        "profiles_disjoint": True,
        "summary": {
            k: {
                "rows": len(v),
                "class_0": int((y[v] == 0).sum()),
                "class_1": int((y[v] == 1).sum()),
                "profiles": len(set(groups[v])),
            }
            for k, v in parts.items()
        },
    }
    return parts, info


def training_baselines(frame: pd.DataFrame) -> dict:
    def describe(values: pd.Series) -> dict:
        if values.notna().sum() == 0:
            return {
                "mean": None,
                "std": None,
                "median": None,
                "minimum": None,
                "maximum": None,
                "missing_count": len(values),
                "frequencies": {},
            }
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "median": float(values.median()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "missing_count": int(values.isna().sum()),
            "frequencies": {
                str(k): float(v) for k, v in values.value_counts(normalize=True).items()
            },
        }

    return {
        "partition": "train",
        "rows": len(frame),
        "features": {f: describe(frame[f]) for f in FEATURE_NAMES},
        "by_class": {
            str(c): {f: describe(frame.loc[frame[TARGET] == c, f]) for f in FEATURE_NAMES}
            for c in [0, 1]
        },
    }
