"""
Loads the trained model + preprocessing artifacts once, and exposes a
single predict_risk() function used by the Flask routes.
"""

import json

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = "models"

_model = joblib.load(f"{MODEL_DIR}/best_model.pkl")
_scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
_gender_enc = joblib.load(f"{MODEL_DIR}/gender_encoder.pkl")
_smoke_enc = joblib.load(f"{MODEL_DIR}/smoking_encoder.pkl")

with open(f"{MODEL_DIR}/feature_cols.json") as f:
    FEATURE_COLS = json.load(f)

with open(f"{MODEL_DIR}/model_info.json") as f:
    MODEL_INFO = json.load(f)

MODEL_NAME = MODEL_INFO["best_model"]
USES_SCALER = MODEL_INFO["uses_scaler"]


def _safe_encode(encoder, value, fallback=0):
    """Encode a category, falling back gracefully if unseen."""
    try:
        return int(encoder.transform([value])[0])
    except ValueError:
        return fallback


def risk_label(prob_percent):
    if prob_percent < 30:
        return "Low Risk", "#1F6F5C"
    elif prob_percent < 60:
        return "Moderate Risk", "#E08E45"
    else:
        return "High Risk", "#C1443C"


def recommendations_for(inputs, prob_percent):
    tips = []
    if prob_percent >= 60:
        tips.append("Consult an endocrinologist / physician for a formal diagnostic test (fasting glucose or OGTT) as soon as possible.")
    elif prob_percent >= 30:
        tips.append("Schedule a check-up with your doctor and monitor your blood glucose periodically.")
    else:
        tips.append("Maintain your current healthy habits and go for routine annual check-ups.")

    if inputs["bmi"] >= 25:
        tips.append("Your BMI indicates overweight/obesity — a structured diet and 150 min/week of exercise can meaningfully lower risk.")
    if inputs["hba1c"] >= 5.7:
        tips.append("Your HbA1c is above the healthy range — reduce refined sugar/carbohydrate intake and recheck in 3 months.")
    if inputs["glucose"] >= 140:
        tips.append("Blood glucose level is elevated — avoid sugary drinks and consider a post-meal walk routine.")
    if inputs["hypertension"] == 1:
        tips.append("Keep your blood pressure controlled — it compounds diabetes-related cardiovascular risk.")
    if inputs["smoking_history"] in ("current", "former"):
        tips.append("Quitting/staying away from smoking will significantly reduce your overall metabolic risk.")

    tips.append("This tool is an AI-based screening aid, not a medical diagnosis. Always consult a certified doctor.")
    return tips


def predict_risk(inputs: dict):
    """
    inputs = {
        gender, age, hypertension, heart_disease, smoking_history,
        bmi, hba1c, glucose
    }
    """
    gender_enc = _safe_encode(_gender_enc, inputs["gender"])
    smoke_enc = _safe_encode(_smoke_enc, inputs["smoking_history"])
    glucose_hba1c_ratio = inputs["glucose"] / (inputs["hba1c"] * 10)

    row = {
        "gender_enc": gender_enc,
        "age": inputs["age"],
        "hypertension": inputs["hypertension"],
        "heart_disease": inputs["heart_disease"],
        "smoking_enc": smoke_enc,
        "bmi": inputs["bmi"],
        "HbA1c_level": inputs["hba1c"],
        "blood_glucose_level": inputs["glucose"],
        "glucose_hba1c_ratio": glucose_hba1c_ratio,
    }
    X = pd.DataFrame([[row[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)

    if USES_SCALER:
        X = _scaler.transform(X)

    prob = _model.predict_proba(X)[0][1]
    prob_percent = round(float(prob) * 100, 1)
    label, color = risk_label(prob_percent)

    # A simple 0-100 "health score" — inverse of risk, nudged by lifestyle factors
    health_score = round(max(0, 100 - prob_percent), 1)

    feature_contributions = None
    if hasattr(_model, "feature_importances_"):
        importances = _model.feature_importances_
        pairs = sorted(zip(FEATURE_COLS, importances), key=lambda p: p[1], reverse=True)
        feature_contributions = [(name, round(float(val) * 100, 1)) for name, val in pairs[:5]]

    return {
        "risk_percent": prob_percent,
        "risk_label": label,
        "risk_color": color,
        "health_score": health_score,
        "model_used": MODEL_NAME,
        "recommendations": recommendations_for(inputs, prob_percent),
        "feature_contributions": feature_contributions,
    }
