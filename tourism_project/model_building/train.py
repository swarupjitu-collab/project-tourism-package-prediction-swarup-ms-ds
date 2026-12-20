"""
Model Training with Experiment Tracking - Job 3 of the Tourism Package Prediction MLOps pipeline
================================================================================================
  1. Connects to the MLflow tracking server (http://127.0.0.1:5000 by default). If no server is reachable,
     it falls back to a local ./mlruns file store, so experiment tracking never blocks training.
  2. Loads Xtrain / Xtest / ytrain / ytest downloaded from the `data-splits` workflow artifact.
  3. Defines the model - preprocessing (imputation, scaling, one-hot encoding) + XGBoost classifier with
     class-imbalance weighting - and the hyper-parameter grid.
  4. Tunes the model with GridSearchCV (5-fold stratified CV, refit on F1) and logs EVERY tuned parameter
     combination as a nested MLflow run (parameters + mean/std of F1, recall, precision, ROC-AUC, accuracy).
  5. Picks the decision threshold that maximises F1 on out-of-fold training predictions (no test leakage).
  6. Evaluates the best model on the train and held-out test sets; logs metrics, reports and plots.
  7. Applies the quality gate (minimum test F1 / recall / ROC-AUC). A failure exits with code 1, so the
     pipeline stops and nothing is deployed.
  8. Saves the best model and its metadata to tourism_project/deployment/ so the pipeline can commit them.
"""
import hashlib
import json
import os
import platform
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                              # headless plotting (CI runners have no display)
import matplotlib.pyplot as plt
import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------------------------------------------------------------------------------
# Configuration (the workflow can override the tracking URI, experiment name and gate thresholds)
# ------------------------------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]                      # .../tourism_project
DEPLOYMENT_DIR = PROJECT_DIR / "deployment"
MODEL_PATH = DEPLOYMENT_DIR / "best_tourism_model_v1.joblib"
METADATA_PATH = DEPLOYMENT_DIR / "model_metadata.json"
DATASET_PATH = PROJECT_DIR / "data" / "tourism.csv"
SPLIT_DIR = Path(os.getenv("SPLIT_DIR", "."))                         # where the data-splits artifact lands
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "tourism-package-prediction-training")
MIN_TEST_F1 = float(os.getenv("MIN_TEST_F1", "0.60"))
MIN_TEST_RECALL = float(os.getenv("MIN_TEST_RECALL", "0.60"))
MIN_TEST_ROC_AUC = float(os.getenv("MIN_TEST_ROC_AUC", "0.80"))

RANDOM_STATE = 42
CV_FOLDS = 5
TARGET = "ProdTaken"
NUMERIC_FEATURES = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_FEATURES = ["TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation"]

# Hyper-parameter grid: model capacity (trees, depth), learning speed, row/column sampling and leaf
# regularisation. 2 x 3 x 2 x 2 x 2 x 2 = 96 combinations x 5 folds = 480 fits (a few minutes on a runner).
PARAM_GRID = {
    "xgbclassifier__n_estimators": [200, 300],
    "xgbclassifier__max_depth": [4, 6, 8],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__subsample": [0.8, 1.0],
    "xgbclassifier__colsample_bytree": [0.6, 0.8],
    "xgbclassifier__min_child_weight": [1, 3],
}
SCORING = {"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc", "accuracy": "accuracy"}
REFIT_METRIC = "f1"      # balances catching buyers (recall) with not wasting sales calls (precision)


def banner(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def short(name):
    """'xgbclassifier__max_depth' -> 'max_depth'; 'pipeline-2__Gender_Male' -> 'Gender_Male'."""
    return name.split("__", 1)[-1]


def configure_tracking():
    """Use the MLflow server if it answers /health, otherwise fall back to a local file store."""
    uri = TRACKING_URI
    if uri.startswith("http"):
        for _ in range(15):
            try:
                with urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=3) as response:
                    if response.status == 200:
                        print(f"MLflow tracking server reachable at {uri}")
                        break
            except Exception:
                time.sleep(2)
        else:
            uri = Path("mlruns").resolve().as_uri()
            print(f"WARNING: no MLflow server at {TRACKING_URI} - logging to local file store {uri}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    print(f"MLflow experiment: {EXPERIMENT_NAME}")
    return uri


def load_splits():
    """Load the four CSV files produced by prep.py (downloaded from the data-splits artifact)."""
    paths = {name: SPLIT_DIR / f"{name}.csv" for name in ("Xtrain", "Xtest", "ytrain", "ytest")}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Split files not found (download the data-splits artifact first): {missing}")
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    Xtrain, Xtest = pd.read_csv(paths["Xtrain"]), pd.read_csv(paths["Xtest"])
    for name, frame in (("Xtrain", Xtrain), ("Xtest", Xtest)):
        absent = [c for c in features if c not in frame.columns]
        if absent:
            raise ValueError(f"{name} is missing feature columns: {absent}")
    ytrain = pd.read_csv(paths["ytrain"]).squeeze("columns").astype(int)
    ytest = pd.read_csv(paths["ytest"]).squeeze("columns").astype(int)
    return Xtrain[features], Xtest[features], ytrain, ytest


def build_pipeline(scale_pos_weight):
    """Preprocessing + XGBoost in ONE scikit-learn pipeline, so the app gets identical transformations."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
    preprocessor = make_column_transformer((numeric, NUMERIC_FEATURES), (categorical, CATEGORICAL_FEATURES))
    classifier = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,      # up-weights the minority class (buyers)
        random_state=RANDOM_STATE,
        n_jobs=1,                               # parallelism comes from GridSearchCV
    )
    return make_pipeline(preprocessor, classifier)


def evaluate(model, X, y, threshold):
    """Classification metrics at the chosen decision threshold + threshold-free ranking metrics."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
    }
    return {k: float(v) for k, v in metrics.items()}, pred


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    banner("1. EXPERIMENT TRACKING SET-UP")
    tracking_uri = configure_tracking()

    banner("2. LOAD TRAIN / TEST SPLITS (workflow artifact: data-splits)")
    Xtrain, Xtest, ytrain, ytest = load_splits()
    neg, pos = int((ytrain == 0).sum()), int((ytrain == 1).sum())
    scale_pos_weight = round(neg / pos, 4)
    print(f"Xtrain {Xtrain.shape} | Xtest {Xtest.shape} | train purchase rate {ytrain.mean():.2%} "
          f"| test purchase rate {ytest.mean():.2%}")
    print(f"Class weighting: scale_pos_weight = negatives / positives = {neg} / {pos} = {scale_pos_weight}")

    pipeline = build_pipeline(scale_pos_weight)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    n_candidates = int(np.prod([len(v) for v in PARAM_GRID.values()]))

    with mlflow.start_run(run_name="xgboost-gridsearch") as parent_run:
        run_id = parent_run.info.run_id
        mlflow.set_tags({
            "stage": "hyperparameter-tuning",
            "environment": "github-actions" if os.getenv("GITHUB_ACTIONS") == "true" else "development",
            "git_commit": os.getenv("GITHUB_SHA", "local-run"),
            "github_run_id": os.getenv("GITHUB_RUN_ID", "local-run"),
            "model_family": "XGBoost",
        })
        mlflow.log_params({
            "model": "XGBClassifier (sklearn Pipeline)",
            "cv_folds": CV_FOLDS,
            "refit_metric": REFIT_METRIC,
            "n_candidates": n_candidates,
            "scale_pos_weight": scale_pos_weight,
            "train_rows": len(Xtrain),
            "test_rows": len(Xtest),
            "n_features": Xtrain.shape[1],
            "param_grid": json.dumps({short(k): v for k, v in PARAM_GRID.items()}),
        })

        # ------------------------------------------------------------ 3. Hyper-parameter tuning
        banner(f"3. HYPER-PARAMETER TUNING - GridSearchCV: {n_candidates} combinations x {CV_FOLDS} folds")
        start = time.time()
        grid = GridSearchCV(pipeline, PARAM_GRID, scoring=SCORING, refit=REFIT_METRIC, cv=cv,
                            n_jobs=-1, return_train_score=True)
        grid.fit(Xtrain, ytrain)
        tuning_seconds = time.time() - start
        print(f"Tuning finished in {tuning_seconds:.1f} s")

        # Log every tuned combination as a nested child run (easy side-by-side comparison in the UI)
        results = grid.cv_results_
        for i, params in enumerate(results["params"]):
            with mlflow.start_run(run_name=f"candidate-{i + 1:03d}", nested=True):
                mlflow.log_params({short(k): v for k, v in params.items()})
                child_metrics = {f"cv_mean_{m}": float(results[f"mean_test_{m}"][i]) for m in SCORING}
                child_metrics.update({f"cv_std_{m}": float(results[f"std_test_{m}"][i]) for m in SCORING})
                child_metrics["cv_mean_train_f1"] = float(results["mean_train_f1"][i])
                child_metrics["rank_by_f1"] = int(results["rank_test_f1"][i])
                child_metrics["mean_fit_time_sec"] = float(results["mean_fit_time"][i])
                mlflow.log_metrics(child_metrics)
                mlflow.set_tags({"stage": "candidate", "is_best": str(i == grid.best_index_)})
        print(f"Logged {len(results['params'])} tuned parameter combinations as nested MLflow runs")

        leaderboard = (pd.DataFrame(results["params"]).rename(columns=short)
                       .assign(cv_f1=results["mean_test_f1"], cv_recall=results["mean_test_recall"],
                               cv_precision=results["mean_test_precision"], cv_roc_auc=results["mean_test_roc_auc"])
                       .sort_values("cv_f1", ascending=False))
        print("\nTop 10 parameter combinations (5-fold CV means):")
        print(leaderboard.head(10).round(4).to_string(index=False))

        best_model = grid.best_estimator_
        best_params = {short(k): v for k, v in grid.best_params_.items()}
        print(f"\nBest parameters : {best_params}")
        print(f"Best CV F1      : {grid.best_score_:.4f}")
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metrics({"best_cv_f1": float(grid.best_score_), "tuning_seconds": tuning_seconds})
        mlflow.log_text(leaderboard.to_csv(index=False), "tuning/leaderboard.csv")

        # ------------------------------------------------------------ 4. Decision threshold
        banner("4. DECISION THRESHOLD - maximise F1 on out-of-fold training predictions")
        oof_proba = cross_val_predict(best_model, Xtrain, ytrain, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        thresholds = np.round(np.arange(0.20, 0.81, 0.01), 2)
        threshold_table = pd.DataFrame({
            "threshold": thresholds,
            "precision": [precision_score(ytrain, (oof_proba >= t).astype(int), zero_division=0) for t in thresholds],
            "recall": [recall_score(ytrain, (oof_proba >= t).astype(int)) for t in thresholds],
            "f1": [f1_score(ytrain, (oof_proba >= t).astype(int)) for t in thresholds],
        })
        best_threshold = float(threshold_table.loc[threshold_table["f1"].idxmax(), "threshold"])
        oof_f1_default = float(threshold_table.loc[np.isclose(threshold_table["threshold"], 0.5), "f1"].iloc[0])
        print(f"Out-of-fold F1 at 0.50 : {oof_f1_default:.4f}")
        print(f"Chosen threshold       : {best_threshold:.2f}  (out-of-fold F1 = {threshold_table['f1'].max():.4f})")
        mlflow.log_param("decision_threshold", best_threshold)
        mlflow.log_metrics({"oof_f1_at_0_5": oof_f1_default, "oof_f1_at_threshold": float(threshold_table["f1"].max())})
        mlflow.log_text(threshold_table.round(4).to_csv(index=False), "tuning/threshold_analysis.csv")

        # ------------------------------------------------------------ 5. Evaluation
        banner("5. MODEL EVALUATION - train vs held-out test")
        train_metrics, _ = evaluate(best_model, Xtrain, ytrain, best_threshold)
        test_metrics, test_pred = evaluate(best_model, Xtest, ytest, best_threshold)
        comparison = pd.DataFrame({"train": train_metrics, "test": test_metrics})
        print(comparison.round(4).to_string())
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        report = classification_report(ytest, test_pred, target_names=["Not purchased (0)", "Purchased (1)"], digits=4)
        cm = confusion_matrix(ytest, test_pred)
        print("\nClassification report (test set):\n" + report)
        print("Confusion matrix (test set) [rows = actual, columns = predicted]:")
        print(pd.DataFrame(cm, index=["actual 0", "actual 1"], columns=["pred 0", "pred 1"]).to_string())
        mlflow.log_text(report, "evaluation/classification_report_test.txt")

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(cm, display_labels=["Not purchased", "Purchased"]).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Test confusion matrix (threshold {best_threshold:.2f})")
        fig.tight_layout()
        mlflow.log_figure(fig, "evaluation/confusion_matrix_test.png")
        plt.close(fig)

        feature_names = [short(n) for n in best_model[:-1].get_feature_names_out()]
        importance = (pd.Series(best_model[-1].feature_importances_, index=feature_names)
                      .sort_values(ascending=False))
        print("\nTop 10 features by XGBoost importance (gain):")
        print(importance.head(10).round(4).to_string())
        mlflow.log_text(importance.round(6).to_csv(header=["importance"]), "evaluation/feature_importance.csv")

        # ------------------------------------------------------------ 6. Quality gate
        banner("6. QUALITY GATE")
        gate = {
            "test_f1": (test_metrics["f1"], MIN_TEST_F1),
            "test_recall": (test_metrics["recall"], MIN_TEST_RECALL),
            "test_roc_auc": (test_metrics["roc_auc"], MIN_TEST_ROC_AUC),
        }
        for name, (value, minimum) in gate.items():
            print(f"{name:<13}: {value:.4f}  (minimum {minimum:.2f})  -> {'PASS' if value >= minimum else 'FAIL'}")
        gate_passed = all(value >= minimum for value, minimum in gate.values())
        mlflow.set_tag("quality_gate", "passed" if gate_passed else "failed")

        # ------------------------------------------------------------ 7. Save the model for deployment
        if gate_passed:
            banner("7. SAVE THE BEST MODEL FOR DEPLOYMENT")
            DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(best_model, MODEL_PATH)
            metadata = {
                "model_file": MODEL_PATH.name,
                "algorithm": "XGBoost classifier in a scikit-learn Pipeline (imputation + scaling + one-hot encoding)",
                "target": TARGET,
                "positive_class_meaning": "customer purchases the Wellness Tourism Package",
                "decision_threshold": best_threshold,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "best_params": best_params,
                "cv_best_f1": float(grid.best_score_),
                "metrics": {"train": train_metrics, "test": test_metrics},
                "confusion_matrix_test": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
                "quality_gate": {"min_test_f1": MIN_TEST_F1, "min_test_recall": MIN_TEST_RECALL,
                                 "min_test_roc_auc": MIN_TEST_ROC_AUC, "passed": True},
                "training_data": {
                    "train_rows": len(Xtrain), "test_rows": len(Xtest),
                    "train_purchase_rate": float(ytrain.mean()),
                    "dataset_sha256": sha256_of(DATASET_PATH) if DATASET_PATH.is_file() else "unknown",
                },
                "top_features": importance.head(10).round(6).to_dict(),
                "library_versions": {
                    "python": platform.python_version(), "scikit-learn": sklearn.__version__,
                    "xgboost": xgb.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                    "joblib": joblib.__version__, "mlflow": mlflow.__version__,
                },
                "mlflow": {"tracking_uri": tracking_uri, "experiment": EXPERIMENT_NAME, "run_id": run_id},
                "git_commit": os.getenv("GITHUB_SHA", "local-run"),
                "github_run_id": os.getenv("GITHUB_RUN_ID", "local-run"),
                "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=str))
            mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")
            mlflow.log_artifact(str(METADATA_PATH), artifact_path="model")
            print(f"Model saved    : {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")
            print(f"Metadata saved : {METADATA_PATH}")
        print(f"\nMLflow run id  : {run_id}")

    if not gate_passed:
        print("\nQUALITY GATE FAILED - the model is NOT saved and the pipeline stops before deployment.")
        return 1
    print("\nTraining completed successfully - model ready for validation and deployment.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
