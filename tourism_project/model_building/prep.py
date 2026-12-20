"""
Data Preparation - Job 2 of the Tourism Package Prediction MLOps pipeline
=========================================================================
  1. Load the registered dataset directly from the repository data folder (tourism_project/data/tourism.csv).
  2. Clean the data:
       - remove unnecessary columns: the CSV export index ('Unnamed: 0') and the CustomerID identifier,
         which carry no predictive signal and would only let a model memorise individual rows;
       - keep only the modelling schema (18 features + target);
       - trim stray whitespace in text columns and fix the 'Fe Male' typo in Gender;
       - enforce numeric data types and keep only rows with a valid binary target;
       - remove exact duplicate customer records (they would leak between the train and test sets).
  3. Split the cleaned data into train (80%) and test (20%) sets, stratified on the target so both keep
     the same purchase rate, with a fixed random seed for reproducibility.
  4. Save Xtrain.csv, Xtest.csv, ytrain.csv and ytest.csv locally; the GitHub Actions workflow uploads them
     as the `data-splits` artifact so the model-training job can download them.
Missing-value imputation is intentionally NOT done here: it lives inside the model pipeline (fitted on the
training data only), avoiding leakage and guaranteeing identical treatment at inference time in the app.
"""
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]                            # .../tourism_project
DATASET_PATH = Path(os.getenv("DATASET_PATH", str(PROJECT_DIR / "data" / "tourism.csv")))
OUTPUT_DIR = Path(os.getenv("SPLIT_OUTPUT_DIR", "."))      # repo root in GitHub Actions, /content in Colab

TARGET = "ProdTaken"
TEST_SIZE = 0.20
RANDOM_STATE = 42
NUMERIC_COLUMNS = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_COLUMNS = ["TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation"]
IDENTIFIER_COLUMNS = ["CustomerID"]
VALUE_FIXES = {"Gender": {"Fe Male": "Female"}}


def main():
    # ---------------------------------------------------------------- 1. Load from the repo data folder
    if not DATASET_PATH.is_file():
        print(f"Dataset not found: {DATASET_PATH}")
        return 1
    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded from repository data folder: {DATASET_PATH}")
    print(f"Raw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    log = []

    # ---------------------------------------------------------------- 2a. Remove unnecessary columns
    unnecessary = ([c for c in df.columns if str(c).startswith("Unnamed")]
                   + [c for c in IDENTIFIER_COLUMNS if c in df.columns])
    df = df.drop(columns=unnecessary)
    log.append(("Removed unnecessary columns", ", ".join(unnecessary) or "none"))

    required = [TARGET] + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"Missing required columns: {missing}")
        return 1
    outside_schema = [c for c in df.columns if c not in required]
    log.append(("Removed columns outside the modelling schema", ", ".join(outside_schema) or "none"))
    df = df[required].copy()

    # ---------------------------------------------------------------- 2b. Standardise text values
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
    for col, mapping in VALUE_FIXES.items():
        n_fixed = int(df[col].isin(list(mapping)).sum())
        df[col] = df[col].replace(mapping)
        log.append((f"Standardised {col} values {mapping}", f"{n_fixed} rows"))

    # ---------------------------------------------------------------- 2c. Types and valid target
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    invalid_target = ~df[TARGET].isin([0, 1])
    df = df.loc[~invalid_target].copy()
    df[TARGET] = df[TARGET].astype(int)
    log.append(("Dropped rows with a missing / invalid target", f"{int(invalid_target.sum())} rows"))

    # ---------------------------------------------------------------- 2d. Duplicates
    n_duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(("Removed exact duplicate records", f"{n_duplicates} rows"))
    log.append(("Missing values left for in-pipeline imputation", f"{int(df.isna().sum().sum())} cells"))

    print("\nCleaning log:")
    for step, detail in log:
        print(f"  - {step:<50}: {detail}")
    print(f"\nCleaned dataset: {df.shape[0]:,} rows x {df.shape[1] - 1} features + target")

    # ---------------------------------------------------------------- 3. Stratified train/test split
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    # ---------------------------------------------------------------- 4. Save the splits locally
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {"Xtrain.csv": Xtrain, "Xtest.csv": Xtest, "ytrain.csv": ytrain, "ytest.csv": ytest}
    for name, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / name, index=False)

    print(f"\nTrain/test split (test_size={TEST_SIZE}, stratified on {TARGET}, random_state={RANDOM_STATE}):")
    print(f"  {'set':<7}{'rows':>8}{'features':>10}{'purchasers':>12}{'purchase rate':>15}")
    for name, Xs, ys in [("train", Xtrain, ytrain), ("test", Xtest, ytest)]:
        print(f"  {name:<7}{len(Xs):>8,}{Xs.shape[1]:>10}{int(ys.sum()):>12,}{ys.mean():>15.2%}")
    print("\nSaved files (uploaded by the workflow as the 'data-splits' artifact):")
    for name in outputs:
        path = OUTPUT_DIR / name
        print(f"  {path.resolve()}  ({path.stat().st_size:,} bytes)")
    print("\nData preparation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
