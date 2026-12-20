# Tourism Package Prediction - End-to-End MLOps Pipeline

[![MLOps pipeline](https://github.com/swarupjitu-collab/project-tourism-package-prediction-swarup-ms-ds/actions/workflows/pipeline.yml/badge.svg)](https://github.com/swarupjitu-collab/project-tourism-package-prediction-swarup-ms-ds/actions/workflows/pipeline.yml)

Predicts whether a **"Visit with Us"** customer will purchase the new **Wellness Tourism Package** *before*
the sales team contacts them, so marketing can prioritise the right customers.
Everything from data registration to deployment runs automatically on **GitHub Actions** on every push to `main`.

## Live application
Streamlit Community Cloud app: [https://project-tourism-package-prediction-swarup-ms-ds-cyntutfxdzeppm.streamlit.app](https://project-tourism-package-prediction-swarup-ms-ds-cyntutfxdzeppm.streamlit.app)

## Pipeline (`.github/workflows/pipeline.yml`)
| Job | Script | Output / gate |
|---|---|---|
| 1. Register Dataset | `tourism_project/model_building/data_register.py` | Schema + quality checks, dataset fingerprint -> artifact `registered-data` |
| 2. Data Preparation | `tourism_project/model_building/prep.py` | Cleaning, de-duplication, stratified 80/20 split -> artifact `data-splits` |
| 3. Model Training (MLflow) | `tourism_project/model_building/train.py` | XGBoost + GridSearchCV, every combination tracked in MLflow, quality gate -> artifacts `trained-model`, `mlflow-tracking-logs` |
| 4. Validate and Deploy Model | `tourism_project/model_building/validate.py` | Serving-environment checks + headless Streamlit test, then the model is committed to `main` |

## Repository structure
```
.github/workflows/pipeline.yml      CI/CD workflow
tourism_project/
  data/tourism.csv                  registered dataset
  model_building/                   data_register.py, prep.py, train.py, validate.py
  deployment/                       app.py, requirements.txt, model + metadata (committed by the pipeline)
  requirements.txt                  pipeline dependencies
```

## Run locally
```bash
pip install -r tourism_project/requirements.txt
python tourism_project/model_building/data_register.py
python tourism_project/model_building/prep.py
mlflow ui --port 5000 &                       # optional: tracking UI at http://127.0.0.1:5000
python tourism_project/model_building/train.py
pip install -r tourism_project/deployment/requirements.txt
python tourism_project/model_building/validate.py
streamlit run tourism_project/deployment/app.py
```

## Tech stack
Python 3.11 | pandas | scikit-learn | XGBoost | MLflow | Streamlit | GitHub Actions

*Author: Swarup Patra - PGP-AIML, Advanced Machine Learning and MLOps project.*
