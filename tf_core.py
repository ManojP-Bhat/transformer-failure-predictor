"""Core logic for the transformer failure predictor.

Implements the method of the paper "Dynamic Feature-Weighted AdaBoost for
Predicting Localized Distribution Transformer Failures":

* physics-informed features from IEEE C57.91-2011 (top-oil proxy, hot-spot
  temperature, aging acceleration factor F_AA, thermal stress index, 24-hour
  cumulative thermal stress, load volatility index, rate of change),
* the 35 degC stratification: an electrical-load regime and a thermodynamic
  regime, each with its own AdaBoost ensemble,
* a benchmark of tree ensembles on the same features.

The training data is SYNTHETIC: it is generated from the same physics so the
app runs without the original 12,500-record SCADA dataset. Model scores shown
by the app therefore describe the synthetic data, not the paper's results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# --- IEEE C57.91-2011 parameters for a typical ONAN distribution transformer ---
D_TO_R = 55.0   # rated top-oil rise over ambient (degC)
D_H_R = 25.0    # rated hot-spot rise over top oil (degC)
R_LOSS = 5.0    # ratio of load loss to no-load loss
N_EXP = 0.8     # oil exponent
M_EXP = 0.8     # winding exponent
REGIME_BOUNDARY = 35.0  # degC, ambient temperature that switches regimes

RAW_INPUTS = [
    "ambient_c", "load_pct", "avg_ambient_24h_c", "peak_load_24h_pct",
    "load_variability_7d_pct", "load_rise_45min_pct", "age_years",
    "maintenance_lag_days", "outages_4w", "acetylene_ppm",
]

FEATURES = [
    "load_factor", "top_oil_proxy_c", "hot_spot_c", "f_aa", "tsi", "cts_24h",
    "lvi", "roc_c_per_h", "age_years", "maintenance_lag_days", "outages_4w",
    "acetylene_ppm",
]

FEATURE_LABELS = {
    "load_factor": "Load factor K",
    "top_oil_proxy_c": "Top-oil proxy (°C)",
    "hot_spot_c": "Hot-spot temperature (°C)",
    "f_aa": "Aging acceleration F_AA",
    "tsi": "Thermal stress index",
    "cts_24h": "Cumulative thermal stress (24 h)",
    "lvi": "Load volatility index",
    "roc_c_per_h": "Top-oil rate of change (°C/h)",
    "age_years": "Transformer age (years)",
    "maintenance_lag_days": "Maintenance lag (days)",
    "outages_4w": "Outages, last 4 weeks",
    "acetylene_ppm": "Acetylene C2H2 (ppm)",
}

THERMAL_FEATURES = {"top_oil_proxy_c", "hot_spot_c", "f_aa", "tsi", "cts_24h"}
LOAD_FEATURES = {"load_factor", "lvi", "roc_c_per_h"}


# ----------------------------- physics features -----------------------------
def top_oil(ambient_c, k):
    """Eq. (21): steady-state top-oil temperature proxy."""
    k = np.asarray(k, dtype=float)
    return ambient_c + D_TO_R * ((k**2 * R_LOSS + 1) / (R_LOSS + 1)) ** N_EXP


def hot_spot(ambient_c, k):
    """Winding hot-spot temperature: top oil plus hot-spot rise."""
    k = np.asarray(k, dtype=float)
    return top_oil(ambient_c, k) + D_H_R * k ** (2 * M_EXP)


def aging_factor(hot_spot_c):
    """Eq. (22): Arrhenius aging acceleration factor (1 at 110 degC)."""
    return np.exp(15000.0 / 383.0 - 15000.0 / (np.asarray(hot_spot_c) + 273.0))


def thermal_stress_index(hot_spot_c, k):
    """Thermal stress index: hot-spot ratio times electrical demand.

    The paper writes TSI = (Theta_H/110) * 1/(1 - K), which is undefined at
    rated load (K = 1). This app uses the bounded form (Theta_H/110) * K^2.
    """
    return (np.asarray(hot_spot_c) / 110.0) * np.asarray(k) ** 2


def daily_profile(avg_ambient_c, peak_load_pct):
    """15-minute ambient and load profile for the previous 24 h (96 steps)."""
    t = np.arange(96) / 4.0  # hours
    ambient = avg_ambient_c + 5.0 * np.sin((t - 9.0) / 24.0 * 2 * np.pi)
    # evening peak around 21:00, trough at 05:00
    shape = 0.65 + 0.35 * (0.5 + 0.5 * np.cos((t - 21.0) / 24.0 * 2 * np.pi))
    load = peak_load_pct / 100.0 * shape
    return ambient, load


def cumulative_stress(avg_ambient_c, peak_load_pct):
    """Eq. (24): CTS_24h = sum of F_AA over the last 24 h (hours)."""
    amb, k = daily_profile(avg_ambient_c, peak_load_pct)
    return float(np.sum(aging_factor(hot_spot(amb, k)) * 0.25))


def compute_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw SCADA-style inputs into the model's physics-informed features."""
    k = raw["load_pct"].to_numpy(float) / 100.0
    amb = raw["ambient_c"].to_numpy(float)
    tot = top_oil(amb, k)
    hs = hot_spot(amb, k)
    k_prev = np.clip(k - raw["load_rise_45min_pct"].to_numpy(float) / 100.0, 0.05, None)
    roc = (tot - top_oil(amb, k_prev)) / 0.75
    # vectorised CTS: one 96-step daily profile per record
    amb24, k24 = daily_profile(
        raw["avg_ambient_24h_c"].to_numpy(float)[:, None],
        raw["peak_load_24h_pct"].to_numpy(float)[:, None],
    )
    cts = (aging_factor(hot_spot(amb24, k24)) * 0.25).sum(axis=1)
    out = pd.DataFrame(
        {
            "load_factor": k,
            "top_oil_proxy_c": tot,
            "hot_spot_c": hs,
            "f_aa": aging_factor(hs),
            "tsi": thermal_stress_index(hs, k),
            "cts_24h": cts,
            "lvi": raw["load_variability_7d_pct"].to_numpy(float) / 100.0,
            "roc_c_per_h": roc,
            "age_years": raw["age_years"].to_numpy(float),
            "maintenance_lag_days": raw["maintenance_lag_days"].to_numpy(float),
            "outages_4w": raw["outages_4w"].to_numpy(float),
            "acetylene_ppm": raw["acetylene_ppm"].to_numpy(float),
        },
        index=raw.index,
    )
    return out


def regime_of(ambient_c) -> np.ndarray:
    """Stratification S(theta_a): 'thermodynamic' at or above 35 degC."""
    return np.where(np.asarray(ambient_c) >= REGIME_BOUNDARY, "thermodynamic", "electrical-load")


# ------------------------------ synthetic data ------------------------------
def make_dataset(n: int = 12_500, seed: int = 7) -> pd.DataFrame:
    """Synthetic SCADA records with failure labels driven by the same physics."""
    rng = np.random.default_rng(seed)
    summer = rng.random(n) < 0.35
    ambient = np.where(summer, rng.normal(38, 3, n), rng.normal(26, 4, n)).clip(12, 47)
    raw = pd.DataFrame(
        {
            "ambient_c": ambient.round(1),
            "load_pct": rng.gamma(9, 9, n).clip(20, 145).round(1),
            "avg_ambient_24h_c": (ambient - rng.normal(3, 1.5, n)).clip(10, 44).round(1),
            "peak_load_24h_pct": rng.gamma(10, 9.5, n).clip(30, 150).round(1),
            "load_variability_7d_pct": rng.gamma(3, 5, n).clip(2, 60).round(1),
            "load_rise_45min_pct": rng.normal(2, 6, n).clip(-15, 30).round(1),
            "age_years": rng.uniform(1, 35, n).round(0),
            "maintenance_lag_days": rng.gamma(2, 90, n).clip(5, 900).round(0),
            "outages_4w": rng.poisson(0.7, n),
            "acetylene_ppm": rng.gamma(1.2, 1.5, n).clip(0, 40).round(2),
        }
    )
    f = compute_features(raw)
    thermo = raw["ambient_c"].to_numpy() >= REGIME_BOUNDARY
    asset = (
        0.06 * (f["age_years"] - 15)
        + 0.004 * (f["maintenance_lag_days"] - 180)
        + 0.55 * f["outages_4w"]
        + 0.35 * f["acetylene_ppm"].clip(upper=12)
    )
    load_risk = 6.0 * (f["lvi"] - 0.15) + 0.35 * f["roc_c_per_h"].clip(-5, 25) + 3.0 * (f["load_factor"] - 1.0)
    thermal_risk = 1.6 * np.log1p(f["f_aa"]) + 0.9 * np.log1p(f["cts_24h"]) + 1.5 * (f["tsi"] - 1.0)
    logit = np.where(thermo, -6.2 + 0.6 * asset + 0.4 * load_risk + 1.5 * thermal_risk,
                     -5.4 + 0.9 * asset + 1.1 * load_risk + 0.15 * thermal_risk)
    p = 1.0 / (1.0 + np.exp(-logit))
    raw["failure"] = (rng.random(n) < p).astype(int)
    return raw


# --------------------------------- models -----------------------------------
def _adaboost(seed: int = 7) -> AdaBoostClassifier:
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2, random_state=seed),
        n_estimators=250, learning_rate=0.5, random_state=seed,
    )


def _balanced_weights(y: np.ndarray) -> np.ndarray:
    """Cost-sensitive sample weights so the rare failure class is not ignored."""
    pos = max(y.mean(), 1e-6)
    return np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))


def train_all(df: pd.DataFrame, seed: int = 7) -> dict:
    """Train the stratified AdaBoost and benchmark models; return everything."""
    X = compute_features(df[RAW_INPUTS])
    y = df["failure"].to_numpy()
    reg = regime_of(df["ambient_c"])
    X_tr, X_te, y_tr, y_te, r_tr, r_te = train_test_split(
        X, y, reg, test_size=0.2, random_state=seed, stratify=y
    )

    # Dynamic feature-weighted AdaBoost: one ensemble per thermal regime.
    regime_models, importances = {}, {}
    for name in ("electrical-load", "thermodynamic"):
        m = _adaboost(seed)
        mask = r_tr == name
        m.fit(X_tr[mask], y_tr[mask], sample_weight=_balanced_weights(y_tr[mask]))
        regime_models[name] = m
        importances[name] = pd.Series(m.feature_importances_, index=FEATURES).sort_values(ascending=False)

    def stratified_proba(Xp, regimes):
        p = np.zeros(len(Xp))
        for name, m in regime_models.items():
            mask = regimes == name
            if mask.any():
                p[mask] = m.predict_proba(Xp[mask])[:, 1]
        return p

    rows = []
    pred_strat = (stratified_proba(X_te, r_te) >= 0.5).astype(int)
    rows.append(("Dynamic feature-weighted AdaBoost (proposed)", pred_strat))

    w = _balanced_weights(y_tr)
    bench = {
        "AdaBoost (single model)": _adaboost(seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
    }
    for name, m in bench.items():
        m.fit(X_tr, y_tr, sample_weight=w)
        rows.append((name, m.predict(X_te)))

    results = pd.DataFrame(
        [
            {"Model": n, "Accuracy (%)": 100 * accuracy_score(y_te, p), "F1-score (%)": 100 * f1_score(y_te, p)}
            for n, p in rows
        ]
    )
    cm = confusion_matrix(y_te, pred_strat)
    return {
        "regime_models": regime_models,
        "importances": importances,
        "results": results,
        "confusion": cm,
        "failure_rate": float(y.mean()),
        "n_train": len(y_tr),
        "n_test": len(y_te),
    }


def predict(models: dict, raw: pd.DataFrame) -> pd.DataFrame:
    """Score raw records with the regime-appropriate AdaBoost ensemble."""
    feats = compute_features(raw[RAW_INPUTS])
    regimes = regime_of(raw["ambient_c"])
    proba = np.zeros(len(raw))
    for name, m in models["regime_models"].items():
        mask = regimes == name
        if mask.any():
            proba[mask] = m.predict_proba(feats[mask])[:, 1]
    out = feats.copy()
    out["regime"] = regimes
    out["failure_risk"] = proba
    out["alert"] = np.select(
        [proba >= 0.7, proba >= 0.4], ["Reroute load now", "Watch closely"], "Normal"
    )
    return out
