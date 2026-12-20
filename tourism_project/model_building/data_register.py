"""
Data Registration - Job 1 of the Tourism Package Prediction MLOps pipeline
==========================================================================
Registers the raw dataset that is version-controlled inside the GitHub repository
(tourism_project/data/tourism.csv). The script:
  1. checks that the file exists and is not empty,
  2. validates that every expected column of the data dictionary is present (schema check),
  3. runs data-quality checks (row count, binary target, numeric types, ID uniqueness, category levels),
  4. prints a summary (dtypes, missing values, duplicates, class balance, statistics, category levels),
  5. writes a registry record with the SHA-256 fingerprint of the file (= dataset version) to
     data_registry.json; the workflow uploads it with the CSV as the `registered-data` artifact.
Any failed check ends the script with exit code 1, which stops the pipeline (data-quality gate).
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

# Paths are resolved from this file's location, so the script works from any working directory
PROJECT_DIR = Path(__file__).resolve().parents[1]                             # .../tourism_project
DATASET_PATH = Path(os.getenv("DATASET_PATH", str(PROJECT_DIR / "data" / "tourism.csv")))
REGISTRY_PATH = Path(os.getenv("REGISTRY_PATH", "data_registry.json"))        # working dir (not committed)

# Expected schema, taken from the data dictionary
TARGET = "ProdTaken"
ID_COLUMN = "CustomerID"
NUMERIC_COLUMNS = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_COLUMNS = ["TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation"]
EXPECTED_COLUMNS = [ID_COLUMN, TARGET] + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
MIN_ROWS = 100

# Known category levels: unseen levels are reported as warnings (new data may legitimately add levels)
KNOWN_LEVELS = {
    "TypeofContact": {"Self Enquiry", "Company Invited"},
    "Occupation": {"Salaried", "Small Business", "Large Business", "Free Lancer"},
    "Gender": {"Male", "Female"},
    "ProductPitched": {"Basic", "Deluxe", "Standard", "Super Deluxe", "King"},
    "MaritalStatus": {"Single", "Married", "Divorced", "Unmarried"},
    "Designation": {"Executive", "Manager", "Senior Manager", "AVP", "VP"},
}


def sha256_of(path):
    """Content fingerprint of the file: any change to the data produces a new dataset version id."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def banner(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def main():
    errors, warnings = [], []

    # ---------------------------------------------------------------- 1. File check
    banner("1. FILE CHECK")
    if not DATASET_PATH.is_file() or DATASET_PATH.stat().st_size == 0:
        print(f"FAILED: dataset not found or empty -> {DATASET_PATH}")
        return 1
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset path : {DATASET_PATH}")
    print(f"File size    : {DATASET_PATH.stat().st_size:,} bytes")
    print(f"Shape        : {df.shape[0]:,} rows x {df.shape[1]} columns")

    # ---------------------------------------------------------------- 2. Schema check
    banner("2. SCHEMA CHECK - expected columns")
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    print(f"Expected columns : {len(EXPECTED_COLUMNS)}   Present: {len(EXPECTED_COLUMNS) - len(missing_cols)}")
    print(f"Missing columns  : {missing_cols or 'none'}")
    print(f"Extra columns    : {extra_cols or 'none'}")
    if missing_cols:
        errors.append(f"Missing expected columns: {missing_cols}")
    if extra_cols:
        warnings.append(f"Columns outside the data dictionary (removed during data preparation): {extra_cols}")

    # ---------------------------------------------------------------- 3. Data-quality checks
    banner("3. DATA QUALITY CHECKS")
    results = []

    def check(name, passed, detail, severity="error"):
        status = "PASS" if passed else ("FAIL" if severity == "error" else "WARN")
        results.append((status, name, detail))
        if not passed:
            (errors if severity == "error" else warnings).append(f"{name}: {detail}")

    check("Minimum row count", len(df) >= MIN_ROWS, f"{len(df):,} rows (minimum {MIN_ROWS})")
    if TARGET in df.columns:
        target = pd.to_numeric(df[TARGET], errors="coerce")
        levels = sorted(int(v) for v in target.dropna().unique())
        check("Target complete and numeric", bool(target.notna().all()), f"{int(target.isna().sum())} invalid values")
        check("Target is binary {0, 1}", set(levels).issubset({0, 1}), f"levels found: {levels}")
        check("Both target classes present", len(levels) == 2, f"{len(levels)} class(es) present")
    for col in [c for c in NUMERIC_COLUMNS if c in df.columns]:
        values = pd.to_numeric(df[col], errors="coerce")
        non_numeric = int((values.isna() & df[col].notna()).sum())
        negative = int((values < 0).sum())
        check(f"'{col}' numeric and non-negative", non_numeric == 0 and negative == 0,
              f"{non_numeric} non-numeric, {negative} negative")
    if ID_COLUMN in df.columns:
        duplicated_ids = int(df[ID_COLUMN].duplicated().sum())
        check(f"'{ID_COLUMN}' unique", duplicated_ids == 0, f"{duplicated_ids} duplicated IDs", severity="warning")
    for col, known in KNOWN_LEVELS.items():
        if col in df.columns:
            unseen = sorted(set(df[col].dropna().astype(str).str.strip()) - known)
            check(f"'{col}' levels known", not unseen, f"unseen levels: {unseen or 'none'}", severity="warning")
    print(f"{'STATUS':<7}{'CHECK':<52}DETAIL")
    for status, name, detail in results:
        print(f"{status:<7}{name:<52}{detail}")

    # ---------------------------------------------------------------- 4. Summary
    banner("4. DATASET SUMMARY")
    profile = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "missing": df.isna().sum(),
        "unique": df.nunique(),
    })
    print(profile.to_string())
    feature_cols = [c for c in df.columns if c != ID_COLUMN and not str(c).startswith("Unnamed")]
    print(f"\nExact duplicate rows (all columns)            : {int(df.duplicated().sum())}")
    print(f"Duplicate records ignoring identifier columns : {int(df[feature_cols].duplicated().sum())}")
    if TARGET in df.columns:
        print("\nTarget distribution (ProdTaken):")
        for level, count in df[TARGET].value_counts().sort_index().items():
            print(f"  {level}: {count:,} ({count / len(df):.1%})")
    numeric_present = [c for c in NUMERIC_COLUMNS if c in df.columns]
    print("\nNumeric summary:")
    print(df[numeric_present].describe().T.round(2).to_string())
    print("\nCategory levels (with counts):")
    for col in [c for c in CATEGORICAL_COLUMNS if c in df.columns]:
        counts = df[col].value_counts(dropna=False)
        print(f"  {col:<15}: " + ", ".join(f"{k} ({v})" for k, v in counts.items()))

    # ---------------------------------------------------------------- 5. Registration record
    banner("5. REGISTRATION RESULT")
    try:
        display_path = DATASET_PATH.resolve().relative_to(PROJECT_DIR.parent).as_posix()
    except ValueError:
        display_path = str(DATASET_PATH)
    record = {
        "dataset_name": "tourism",
        "path": display_path,
        "sha256": sha256_of(DATASET_PATH),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(c) for c in df.columns],
        "target_distribution": ({str(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()}
                                if TARGET in df.columns else {}),
        "status": "REJECTED" if errors else "REGISTERED",
        "warnings": warnings,
        "errors": errors,
        "registered_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": os.getenv("GITHUB_SHA", "local-run"),
    }
    REGISTRY_PATH.write_text(json.dumps(record, indent=2))
    for message in warnings:
        print(f"WARNING : {message}")
    for message in errors:
        print(f"ERROR   : {message}")
    print(f"\nDataset version (SHA-256) : {record['sha256']}")
    print(f"Registry record           : {REGISTRY_PATH.resolve()}")
    if errors:
        print("\nREGISTRATION FAILED - fix the data issues above. The pipeline stops here.")
        return 1
    print(f"\nDataset registered successfully ({record['rows']:,} rows, {record['columns']} columns) "
          "- ready for data preparation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
