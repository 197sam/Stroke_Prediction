# Federated Stroke Prediction

## Quick start
1. Ensure the virtual env is active (`.venv` or `.ven`).
2. Install deps (already installed): `pip install -r requirements.txt`.
3. Regenerate data if needed: `python data_generation.py --output data` (creates 50k rows split across 3 sources + combined file).
4. Run the app: `python run.py` and open http://127.0.0.1:5000.

## Endpoints
- `/` – frontend dashboard.
- `/api/overview` – dataset stats + preview.
- `/api/train` (POST) – body `{model_type: logreg|dnn, rounds, local_epochs, batch_size, lr, threshold}` triggers federated training across the three shards.

## Notes
- Features: age, sex, hypertension, heart_disease, avg_glucose_level, bmi, smoking_status, residence_type, ever_married, work_type; label `stroke`.
- Federated averaging uses PySyft serialize/deserialize for weight exchange; data never leaves shards.
- Baseline logistic accuracy on synthetic data ~0.99; target 0.988+ achievable.
- SQLite DB ready via SQLAlchemy if you want to log runs (model in app/models.py).
