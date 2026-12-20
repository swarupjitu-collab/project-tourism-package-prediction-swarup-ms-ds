"""
Streamlit web app - Wellness Tourism Package purchase prediction for "Visit with Us"
====================================================================================
Loads the model that the GitHub Actions pipeline trained, validated and committed next to this file,
collects a customer's profile and sales-interaction details, stores them in a one-row pandas DataFrame
(the exact schema used in training) and returns the purchase probability with a recommended action.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_tourism_model_v1.joblib"        # committed by the CI/CD pipeline
METADATA_PATH = APP_DIR / "model_metadata.json"              # threshold, metrics, lineage
NUMERIC_FEATURES = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting", "NumberOfFollowups",
    "PreferredPropertyStar", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_FEATURES = ["TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation"]

st.set_page_config(page_title="Wellness Tourism Package Predictor", layout="wide")


@st.cache_resource(show_spinner="Loading the trained model...")
def load_model(model_version):
    """Load the committed pipeline once per model version (file timestamp), so a newly committed model is used."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata(model_version):
    """Model metadata written by train.py (decision threshold, metrics, training lineage)."""
    return json.loads(METADATA_PATH.read_text()) if METADATA_PATH.is_file() else {}


st.title("Wellness Tourism Package - Purchase Prediction")
st.write(
    "**Visit with Us** uses this tool to predict whether a customer is likely to purchase the new "
    "**Wellness Tourism Package** *before* the sales team contacts them. Enter the customer's profile and "
    "the sales-interaction details, then click **Predict**."
)

if not MODEL_PATH.is_file():
    st.error("The trained model is not available yet. It is committed automatically by the GitHub Actions "
             "pipeline - wait for the workflow run to finish, then reboot the app.")
    st.stop()

model_version = MODEL_PATH.stat().st_mtime
model = load_model(model_version)
metadata = load_metadata(model_version)
trained_threshold = float(metadata.get("decision_threshold", 0.5))

# ------------------------------------------------------------------ Sidebar: model card + threshold
with st.sidebar:
    st.header("Model card")
    st.write("XGBoost classifier inside a scikit-learn pipeline (imputation, scaling, one-hot encoding), "
             "tuned with GridSearchCV and tracked with MLflow.")
    test_metrics = metadata.get("metrics", {}).get("test", {})
    if test_metrics:
        col_a, col_b = st.columns(2)
        col_a.metric("Test recall", f"{test_metrics.get('recall', 0):.2f}")
        col_b.metric("Test precision", f"{test_metrics.get('precision', 0):.2f}")
        col_a.metric("Test F1", f"{test_metrics.get('f1', 0):.2f}")
        col_b.metric("ROC-AUC", f"{test_metrics.get('roc_auc', 0):.2f}")
    st.caption(f"Trained: {metadata.get('trained_at_utc', 'n/a')} | commit: {str(metadata.get('git_commit', 'n/a'))[:7]}")
    st.header("Decision threshold")
    threshold = st.slider(
        "Probability needed to flag a likely buyer",
        min_value=0.05, max_value=0.95, step=0.01,
        value=min(max(round(trained_threshold, 2), 0.05), 0.95),
        help="Lower: reach more potential buyers (more calls). Higher: fewer, more certain calls. "
             "The default is the F1-optimal threshold chosen during training.",
    )

# ------------------------------------------------------------------ Inputs: customer profile
st.subheader("Customer profile")
c1, c2, c3 = st.columns(3)
with c1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital status", ["Married", "Single", "Unmarried", "Divorced"])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
with c2:
    monthly_income = st.number_input("Gross monthly income", min_value=0, max_value=1_000_000, value=23_000, step=500)
    city_tier = st.selectbox("City tier", [1, 2, 3], format_func=lambda t: f"Tier {t}")
    passport = st.selectbox("Holds a valid passport?", ["Yes", "No"], index=1)
    own_car = st.selectbox("Owns a car?", ["Yes", "No"])
    trips = st.number_input("Average trips per year", min_value=0, max_value=30, value=3, step=1)
with c3:
    persons = st.number_input("People visiting (incl. customer)", min_value=1, max_value=10, value=3, step=1)
    children = st.number_input("Children (below 5) visiting", min_value=0, max_value=10, value=1, step=1)
    property_star = st.selectbox("Preferred hotel rating (stars)", [3, 4, 5])
    contact_type = st.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])

# ------------------------------------------------------------------ Inputs: sales interaction
st.subheader("Sales interaction")
c4, c5 = st.columns(2)
with c4:
    product = st.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    pitch_duration = st.number_input("Duration of pitch (minutes)", min_value=0, max_value=180, value=15, step=1)
with c5:
    followups = st.number_input("Number of follow-ups", min_value=0, max_value=10, value=4, step=1)
    pitch_score = st.slider("Pitch satisfaction score", min_value=1, max_value=5, value=3)

# ------------------------------------------------------------------ Save the inputs into a DataFrame
input_data = pd.DataFrame([{
    "Age": age,
    "CityTier": city_tier,
    "DurationOfPitch": pitch_duration,
    "NumberOfPersonVisiting": persons,
    "NumberOfFollowups": followups,
    "PreferredPropertyStar": property_star,
    "NumberOfTrips": trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": children,
    "MonthlyIncome": monthly_income,
    "TypeofContact": contact_type,
    "Occupation": occupation,
    "Gender": gender,
    "ProductPitched": product,
    "MaritalStatus": marital_status,
    "Designation": designation,
}])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

with st.expander("Customer record sent to the model (one-row DataFrame)"):
    st.dataframe(input_data, hide_index=True)

# ------------------------------------------------------------------ Prediction
if st.button("Predict", type="primary", key="predict"):
    probability = float(model.predict_proba(input_data)[0, 1])
    likely_buyer = probability >= threshold
    st.subheader("Prediction result")
    r1, r2, r3 = st.columns(3)
    r1.metric("Purchase probability", f"{probability:.1%}")
    r2.metric("Decision threshold", f"{threshold:.2f}")
    r3.metric("Predicted ProdTaken", "1 - Yes" if likely_buyer else "0 - No")
    st.progress(min(max(probability, 0.0), 1.0))
    if likely_buyer:
        st.success("Likely to PURCHASE the Wellness Tourism Package - prioritise this customer for a "
                   "personalised sales call and offer.")
    else:
        st.warning("Unlikely to purchase right now - keep the customer in low-cost nurture campaigns "
                   "(e-mail / SMS) rather than a sales call.")

top_features = metadata.get("top_features", {})
if top_features:
    with st.expander("What drives the model? (top features by XGBoost importance)"):
        st.dataframe(pd.DataFrame({"feature": list(top_features), "importance": list(top_features.values())}),
                     hide_index=True)

st.caption("Model trained, validated and deployed automatically by the GitHub Actions MLOps pipeline.")
