# F1 2026 Prediction Model

XGBoost + Random Forest model predicting the 2026 F1 season.

## Setup
`pip install -r requirements.txt`

## Run
python src/data_loader.py
python src/features.py
python src/models.py
streamlit run app/dashboard.py

## Features
- 7-page Streamlit dashboard
- Race and sprint predictions for all 21 rounds
- SHAP explainability
- Live weather impact simulation
- ELO driver ratings
- Trained on 2018-2025 data
