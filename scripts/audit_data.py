"""Validate a CSV and write descriptive EDA without fitting a model."""

import argparse
from pathlib import Path

from ml.artifacts import write_json
from ml.data import audit, file_sha256, read_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/data_audit.json"))
    parser.add_argument("--missing-policy", choices=["impute", "error"], default="impute")
    args = parser.parse_args()
    report = audit(read_data(args.data_path, args.missing_policy), file_sha256(args.data_path))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(f"Validated {report['rows']} rows. Audit: {args.output}")


if __name__ == "__main__":
    main()
