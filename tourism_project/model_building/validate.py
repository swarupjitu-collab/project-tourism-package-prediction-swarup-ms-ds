"""
Deployment Validation Gate - Job 4 of the Tourism Package Prediction MLOps pipeline
====================================================================================
Runs in the SERVING environment (tourism_project/deployment/requirements.txt = the same pinned libraries
that Streamlit Community Cloud installs) BEFORE the model is pushed to the main branch:
  1. the model and metadata files exist and the model loads with the serving library versions;
  2. the scikit-learn / XGBoost versions used for training match the serving versions (pickle safety);
  3. the model re-scores the held-out test split and still meets the quality gate;
  4. the model answers a single-customer request in the app's exact schema with a valid probability,
     including a request that contains a category level never seen in training;
  5. the Streamlit app runs headlessly (streamlit.testing AppTest): it renders, the Predict button
     returns a result and no exception is raised.
Any failure exits with code 1, so the commit / push step is skipped and production stays unchanged.
"""
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import f1_score, recall_score, roc_auc_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEPLOYMENT_DIR = PROJECT_DIR / "deployment"
MODEL_PATH = DEPLOYMENT_DIR / "best_tourism_model_v1.joblib"
METADATA_PATH = DEPLOYMENT_DIR / "model_metadata.json"
APP_PATH = DEPLOYMENT_DIR / "app.py"
SPLIT_DIR = Path(os.getenv("SPLIT_DIR", "."))
MIN_TEST_F1 = float(os.getenv("MIN_TEST_F1", "0.60"))
MIN_TEST_RECALL = float(os.getenv("MIN_TEST_RECALL", "0.60"))
MIN_TEST_ROC_AUC = float(os.getenv("MIN_TEST_ROC_AUC", "0.80"))
REQUIRE_APP_TEST = os.getenv("REQUIRE_APP_TEST", "false").lower() == "true"   # set to true in CI

SAMPLE_CUSTOMER = {
    "Age": 30, "CityTier": 3, "DurationOfPitch": 20, "NumberOfPersonVisiting": 3, "NumberOfFollowups": 5,
    "PreferredPropertyStar": 4, "NumberOfTrips": 4, "Passport": 1, "PitchSatisfactionScore": 4, "OwnCar": 1,
    "NumberOfChildrenVisiting": 1, "MonthlyIncome": 21000, "TypeofContact": "Self Enquiry",
    "Occupation": "Salaried", "Gender": "Male", "ProductPitched": "Basic", "MaritalStatus": "Single",
    "Designation": "Executive",
}
RESULTS = []


def check(name, passed, detail=""):
    RESULTS.append(("PASS" if passed else "FAIL", name, detail))
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
    return passed


def run_app_test():
    """Headless end-to-end test of the Streamlit app with the model that is about to be deployed."""
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        if REQUIRE_APP_TEST:
            check("Streamlit app smoke test", False, "streamlit is not installed in this environment")
        else:
            print("[SKIP] Streamlit app smoke test - streamlit not installed here (enforced in the CI pipeline)")
        return
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    check("App renders without exceptions", len(app.exception) == 0,
          "; ".join(str(e.value)[:200] for e in app.exception))
    check("App shows its title", any("Wellness Tourism" in t.value for t in app.title))
    app.button(key="predict").click().run()
    labels = [m.label for m in app.metric]
    check("Predict button returns a probability without exceptions",
          len(app.exception) == 0 and "Purchase probability" in labels,
          f"metrics shown: {labels}")
    check("App shows a recommended action", len(app.success) + len(app.warning) > 0)


def main():
    print("=" * 100 + "\nDEPLOYMENT VALIDATION GATE\n" + "=" * 100)

    # 1. Artifacts exist and load
    if not (check("Model file present", MODEL_PATH.is_file(), str(MODEL_PATH))
            and check("Metadata file present", METADATA_PATH.is_file(), str(METADATA_PATH))):
        return 1
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text())
    check("Model loads with the serving libraries", hasattr(model, "predict_proba"), type(model).__name__)
    threshold = float(metadata.get("decision_threshold", 0.5))
    features = metadata.get("numeric_features", []) + metadata.get("categorical_features", [])
    check("Metadata contains threshold and feature schema", 0 < threshold < 1 and len(features) == 18,
          f"threshold={threshold}, features={len(features)}")

    # 2. Training vs serving library versions (pickled models must be loaded with the same versions)
    trained = metadata.get("library_versions", {})
    for lib, serving_version in (("scikit-learn", sklearn.__version__), ("xgboost", xgboost.__version__)):
        check(f"{lib} version parity", trained.get(lib) == serving_version,
              f"trained with {trained.get(lib)}, serving {serving_version}")

    # 3. Re-score the held-out test split in the serving environment
    Xtest = pd.read_csv(SPLIT_DIR / "Xtest.csv")[features]
    ytest = pd.read_csv(SPLIT_DIR / "ytest.csv").squeeze("columns").astype(int)
    proba = model.predict_proba(Xtest)[:, 1]
    pred = (proba >= threshold).astype(int)
    f1, recall, auc = f1_score(ytest, pred), recall_score(ytest, pred), roc_auc_score(ytest, proba)
    check("Test F1 meets the gate", f1 >= MIN_TEST_F1, f"{f1:.4f} >= {MIN_TEST_F1}")
    check("Test recall meets the gate", recall >= MIN_TEST_RECALL, f"{recall:.4f} >= {MIN_TEST_RECALL}")
    check("Test ROC-AUC meets the gate", auc >= MIN_TEST_ROC_AUC, f"{auc:.4f} >= {MIN_TEST_ROC_AUC}")
    reference_f1 = metadata.get("metrics", {}).get("test", {}).get("f1")
    if reference_f1 is not None:
        check("Serving F1 reproduces training F1", abs(f1 - reference_f1) <= 0.01,
              f"serving {f1:.4f} vs training {reference_f1:.4f}")

    # 4. Single-request contract used by the app (incl. an unseen category level)
    request = pd.DataFrame([SAMPLE_CUSTOMER])[features]
    p_single = float(model.predict_proba(request)[0, 1])
    check("Single-customer request returns a valid probability", 0.0 <= p_single <= 1.0, f"p={p_single:.4f}")
    unseen = request.copy()
    unseen["Occupation"] = "Retired"                       # level never seen in training
    p_unseen = float(model.predict_proba(unseen)[0, 1])
    check("Unseen category level handled gracefully", 0.0 <= p_unseen <= 1.0, f"p={p_unseen:.4f}")

    # 5. Streamlit app smoke test
    run_app_test()

    failed = [r for r in RESULTS if r[0] == "FAIL"]
    print("=" * 100)
    print(f"{len(RESULTS) - len(failed)} checks passed, {len(failed)} failed")
    if failed:
        print("VALIDATION FAILED - the model will NOT be pushed to the main branch.")
        return 1
    print("VALIDATION PASSED - the model is safe to commit and deploy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
