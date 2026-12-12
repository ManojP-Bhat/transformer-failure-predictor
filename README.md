# Transformer failure predictor

A simple application based on the research paper **"Dynamic Feature-Weighted AdaBoost for
Predicting Localized Distribution Transformer Failures"**.

## What it does

1. **Check a transformer** – enter the current SCADA readings (ambient temperature, load, last
   24 h / 7 days, asset condition). The app computes the paper's physics-informed features:
   - top-oil temperature proxy and hot-spot temperature (IEEE C57.91-2011, eq. 21)
   - aging acceleration factor F_AA (Arrhenius equation, eq. 22)
   - thermal stress index (TSI) and 24-hour cumulative thermal stress (CTS, eq. 24)
   - load volatility index (LVI) and top-oil rate of change (ROC)
   It then applies the **35 °C stratification**: below 35 °C the electrical-load AdaBoost model
   is used, at 35 °C and above the thermodynamic AdaBoost model. It shows the 12-hour failure
   risk and a load-rerouting alert (Normal / Watch closely / Reroute load now).
2. **Fleet scan** – score many transformers from a CSV (or the built-in sample) and rank them by
   risk. `sample_fleet.csv` shows the required columns.
3. **Model and method** – benchmark (proposed stratified AdaBoost vs single AdaBoost, Random
   Forest, Extra Trees, Gradient Boosting), confusion matrix, each regime's feature priorities,
   and the F_AA curve.

## How to run

```
cd D:\Transformer_Failure_Predictor
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860 in the browser. The first start trains the models (about 20 seconds)
and saves them to `model.joblib`; later starts load that file. Delete `model.joblib` to retrain.

## Important notes

- **Synthetic data.** The paper's 12,500-record SCADA dataset is not included, so the app
  generates 12,500 synthetic records from the same physics equations. The scores on the
  "Model and method" page describe this synthetic data. They are **not** the paper's results.
  To use real data, replace `make_dataset()` in `tf_core.py` with a loader for your CSV that
  provides the same raw columns plus a `failure` column (0/1).
- **TSI formula.** The paper's eq. (23), TSI = (Θ_H/110) × 1/(1 − K), is undefined at rated
  load (K = 1) and negative above it, so the app uses the bounded form TSI = (Θ_H/110) × K².
- **Dashboard and API.** As in the paper, the dashboard is built with Gradio, which runs on
  FastAPI. Every action is also an HTTP API endpoint (`/predict`, `/scan_sample`, `/scan_csv`);
  click "Use via API" at the bottom of the page for ready-made Python and JavaScript examples.
- Transformer parameters are typical ONAN values: Δθ_TO,R = 55 °C, Δθ_H,R = 25 °C, R = 5,
  n = m = 0.8 (F_AA = 1 at rated load and 30 °C ambient).

## Files

| File | Purpose |
|---|---|
| `app.py` | Gradio dashboard: the three tabs and the API endpoints |
| `tf_core.py` | Physics features, synthetic data, model training and prediction |
| `model.joblib` | Trained models (created on first run) |
| `sample_fleet.csv` | Example input for the fleet scan |
