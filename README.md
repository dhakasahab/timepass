# Streamlit Inference App

This app loads the scaler and models from `ml_models/` and provides manual and CSV batch prediction.

## Setup

1. Create/activate a Python 3.9+ environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Open the provided local URL in your browser.

## Test data

- Generate sample CSVs matching the model's feature schema:

```bash
python generate_testdata.py
```

- This creates files under `testdata/`:
  - `small.csv`, `medium.csv`, `large.csv`, `edge.csv`, plus `template.csv` (headers only)
- Use any of these CSVs with the app's upload to validate predictions.

## Notes

- The app attempts to infer feature names from `feature_names_in_` on the scaler or models.
- If not available, it falls back to generic names based on the detected number of features.
- CSV uploads must contain columns matching the inferred feature names (case-insensitive supported).

