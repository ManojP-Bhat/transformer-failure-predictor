"""Transformer failure predictor - Gradio dashboard.

Simple application based on the paper "Dynamic Feature-Weighted AdaBoost for
Predicting Localized Distribution Transformer Failures".

Run:  python app.py      then open http://127.0.0.1:7860
Gradio serves the app on FastAPI, so the prediction is also available as an
HTTP API ("Use via API" link at the bottom of the page).
"""

from pathlib import Path
import tempfile

import gradio as gr
import joblib
import numpy as np
import pandas as pd

import tf_core

HERE = Path(__file__).parent
MODEL_FILE = HERE / "model.joblib"


def load_models() -> dict:
    """Load the trained models, or train once on synthetic data and save them."""
    if MODEL_FILE.exists():
        return joblib.load(MODEL_FILE)
    print("Training the AdaBoost models on 12,500 synthetic records (about 20 s)...")
    models = tf_core.train_all(tf_core.make_dataset())
    joblib.dump(models, MODEL_FILE)
    return models


MODELS = load_models()

ALERT_STYLE = {
    "Reroute load now": ("#fdecea", "#b3261e", "Reroute load now",
                         "Shift load to neighbouring feeders and schedule an inspection."),
    "Watch closely": ("#fff4e0", "#8a5300", "Watch closely",
                      "Keep load below rating and recheck in the next interval."),
    "Normal": ("#e8f5e9", "#1b5e20", "Normal", "No action needed."),
}


# ------------------------------- tab 1 ---------------------------------------
def check_transformer(ambient, load, rise, avg_amb, peak, var7, age, lag, outages, c2h2):
    raw = pd.DataFrame([{
        "ambient_c": ambient, "load_pct": load, "avg_ambient_24h_c": avg_amb,
        "peak_load_24h_pct": peak, "load_variability_7d_pct": var7, "load_rise_45min_pct": rise,
        "age_years": age, "maintenance_lag_days": lag, "outages_4w": outages, "acetylene_ppm": c2h2,
    }])
    res = tf_core.predict(MODELS, raw).iloc[0]
    risk = float(res["failure_risk"])
    bg, fg, head, advice = ALERT_STYLE[res["alert"]]
    alert = (
        f"<div style='background:{bg};color:{fg};padding:14px 18px;border-radius:8px;'>"
        f"<div style='font-size:1.25em;font-weight:700'>{head}: failure risk {risk:.0%} in the next 12 hours</div>"
        f"<div>{advice}</div></div>"
    )
    summary = (
        f"| Thermal regime | Hot-spot | Aging factor F_AA | Cumulative stress (24 h) |\n"
        f"|---|---|---|---|\n"
        f"| **{res['regime'].capitalize()}** | {res['hot_spot_c']:.1f} °C | {res['f_aa']:.2f}× | {res['cts_24h']:.1f} |"
    )
    feats = pd.DataFrame({
        "Feature": [tf_core.FEATURE_LABELS[f] for f in tf_core.FEATURES],
        "Value": [round(float(res[f]), 3) for f in tf_core.FEATURES],
    })
    amb24, k24 = tf_core.daily_profile(avg_amb, peak)
    hs24 = tf_core.hot_spot(amb24, k24)
    hours = np.arange(96) / 4.0
    profile = pd.concat([
        pd.DataFrame({"Hour": hours, "Temperature (°C)": hs24, "Series": "Hot-spot"}),
        pd.DataFrame({"Hour": hours, "Temperature (°C)": amb24, "Series": "Ambient"}),
    ])
    label = {"Failure": risk, "No failure": 1 - risk}
    return alert, label, summary, feats, profile


# ------------------------------- tab 2 ---------------------------------------
def sample_fleet(n: int = 40) -> pd.DataFrame:
    df = tf_core.make_dataset(n=n, seed=2026).drop(columns="failure")
    df.insert(0, "transformer_id", [f"TR-{1001 + i}" for i in range(n)])
    return df


def scan(fleet: pd.DataFrame):
    missing = [c for c in tf_core.RAW_INPUTS if c not in fleet.columns]
    if missing:
        raise gr.Error(f"The CSV is missing these columns: {', '.join(missing)}")
    if "transformer_id" not in fleet.columns:
        fleet.insert(0, "transformer_id", [f"TR-{i + 1}" for i in range(len(fleet))])
    s = tf_core.predict(MODELS, fleet)
    table = pd.DataFrame({
        "Transformer": fleet["transformer_id"],
        "Ambient (°C)": fleet["ambient_c"],
        "Load (%)": fleet["load_pct"],
        "Regime": s["regime"],
        "Hot-spot (°C)": s["hot_spot_c"].round(1),
        "F_AA": s["f_aa"].round(2),
        "Failure risk (%)": (100 * s["failure_risk"]).round(1),
        "Action": s["alert"],
    }).sort_values("Failure risk (%)", ascending=False)
    summary = (
        f"| Scanned | Reroute load now | Watch closely | In thermodynamic regime |\n|---|---|---|---|\n"
        f"| **{len(table)}** | **{(table['Action'] == 'Reroute load now').sum()}** | "
        f"**{(table['Action'] == 'Watch closely').sum()}** | **{(table['Regime'] == 'thermodynamic').sum()}** |"
    )
    out = Path(tempfile.gettempdir()) / "fleet_risk.csv"
    table.to_csv(out, index=False)
    return summary, table, str(out)


def scan_sample():
    return scan(sample_fleet())


def scan_upload(file):
    if file is None:
        raise gr.Error("Upload a CSV file first.")
    return scan(pd.read_csv(file))


# ------------------------------- tab 3 data ----------------------------------
results = MODELS["results"].round(2)
cm = MODELS["confusion"]
tn, fp, fn, tp = cm.ravel()
confusion = pd.DataFrame(
    {"": ["Actual: no failure", "Actual: failure"],
     "Predicted: no failure": [tn, fn], "Predicted: failure": [fp, tp]}
)


def importance_frame(name):
    imp = MODELS["importances"][name]
    return pd.DataFrame({"Feature": [tf_core.FEATURE_LABELS[f] for f in imp.index], "Importance": imp.values})


hs_axis = np.arange(60, 151, 2.0)
faa_curve = pd.DataFrame({"Hot-spot temperature (°C)": hs_axis, "F_AA": tf_core.aging_factor(hs_axis)})

# ------------------------------- layout --------------------------------------
INPUTS_HELP = ", ".join(["transformer_id"] + tf_core.RAW_INPUTS)

with gr.Blocks(title="Transformer failure predictor") as demo:
    gr.Markdown(
        "# Transformer failure predictor\n"
        "Dynamic feature-weighted AdaBoost with IEEE C57.91 physics-informed features. "
        "The 35 °C stratification switches between an electrical-load model and a thermodynamic model."
    )

    with gr.Tab("Check a transformer"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("**Now**")
                ambient = gr.Slider(10, 47, 38, step=0.5, label="Ambient temperature (°C)")
                load = gr.Slider(20, 150, 115, step=1, label="Load (% of rating)")
                rise = gr.Slider(-15, 30, 8, step=1, label="Load rise in last 45 min (%)")
            with gr.Column():
                gr.Markdown("**Last 24 hours and 7 days**")
                avg_amb = gr.Slider(10, 44, 34, step=0.5, label="Average ambient, last 24 h (°C)")
                peak = gr.Slider(30, 150, 120, step=1, label="Peak load, last 24 h (%)")
                var7 = gr.Slider(2, 60, 18, step=1, label="Load variability, last 7 days (%)")
            with gr.Column():
                gr.Markdown("**Asset condition**")
                age = gr.Number(22, label="Age (years)", minimum=0, maximum=50, precision=0)
                lag = gr.Number(240, label="Days since last maintenance", minimum=0, maximum=1000, precision=0)
                outages = gr.Number(1, label="Outages in last 4 weeks", minimum=0, maximum=10, precision=0)
                c2h2 = gr.Number(2.5, label="Acetylene C2H2 (ppm)", minimum=0, maximum=50)
        predict_btn = gr.Button("Predict failure risk", variant="primary")
        alert_html = gr.HTML()
        with gr.Row():
            risk_label = gr.Label(label="Failure risk, next 12 hours", num_top_classes=2)
            summary_md = gr.Markdown()
        with gr.Row():
            feats_df = gr.Dataframe(label="Physics-informed features", interactive=False)
            profile_plot = gr.LinePlot(x="Hour", y="Temperature (°C)", color="Series",
                                       title="Last 24 hours, rebuilt from the inputs", height=320)
        with gr.Accordion("How the regime decides the model", open=False):
            gr.Markdown(
                "- **Below 35 °C (electrical-load regime):** failures come mostly from erratic loading and "
                "winding fatigue, so the model leans on load volatility, rate of change and asset history.\n"
                "- **35 °C and above (thermodynamic regime):** overnight oil cooling fails, so the model leans "
                "on the top-oil proxy, hot-spot temperature, F_AA, thermal stress index and 24-hour stress."
            )
        inputs = [ambient, load, rise, avg_amb, peak, var7, age, lag, outages, c2h2]
        outputs = [alert_html, risk_label, summary_md, feats_df, profile_plot]
        predict_btn.click(check_transformer, inputs, outputs, api_name="predict")

    with gr.Tab("Fleet scan"):
        gr.Markdown(f"Score many transformers at once. CSV columns: `{INPUTS_HELP}`")
        with gr.Row():
            sample_btn = gr.Button("Scan sample fleet (40 transformers)", variant="primary")
            upload = gr.File(label="Or upload a CSV", file_types=[".csv"])
            upload_btn = gr.Button("Scan uploaded CSV")
        fleet_md = gr.Markdown()
        fleet_df = gr.Dataframe(label="Transformers ranked by failure risk", interactive=False, max_height=480)
        fleet_file = gr.File(label="Download results")
        sample_btn.click(scan_sample, None, [fleet_md, fleet_df, fleet_file], api_name="scan_sample")
        upload_btn.click(scan_upload, upload, [fleet_md, fleet_df, fleet_file], api_name="scan_csv")

    with gr.Tab("Model and method"):
        gr.Markdown(
            "> **Synthetic training data.** These scores come from 12,500 synthetic records generated from "
            "the paper's physics, because the original SCADA dataset is not bundled with the app. They show "
            "how the method behaves; they are not the results reported in the paper.\n\n"
            f"Training records: **{MODELS['n_train']:,}** · test records: **{MODELS['n_test']:,}** · "
            f"failure rate: **{MODELS['failure_rate']:.1%}**"
        )
        with gr.Row():
            gr.Dataframe(results, label="Benchmark on the test set", interactive=False)
            with gr.Column():
                gr.Dataframe(confusion, label="Confusion matrix (proposed model)", interactive=False)
                gr.Markdown(f"Recall on failures: **{tp / (tp + fn):.1%}** · precision: **{tp / (tp + fp):.1%}**")
        gr.Markdown("### Feature priorities in each thermal regime")
        with gr.Row():
            gr.BarPlot(importance_frame("electrical-load"), x="Feature", y="Importance",
                       title="Electrical-load regime (below 35 °C)", sort="-y", x_label_angle=-45, height=380)
            gr.BarPlot(importance_frame("thermodynamic"), x="Feature", y="Importance",
                       title="Thermodynamic regime (35 °C and above)", sort="-y", x_label_angle=-45, height=380)
        gr.LinePlot(faa_curve, x="Hot-spot temperature (°C)", y="F_AA",
                    title="Aging acceleration factor (IEEE C57.91 Arrhenius equation)", height=320)
        gr.Markdown("F_AA = exp(15000/383 − 15000/(Θ_H + 273)); it equals 1 at the 110 °C rated hot-spot, "
                    "and each +10 °C roughly multiplies insulation aging by 2.5.")

    demo.load(check_transformer, inputs, outputs)


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue"))
