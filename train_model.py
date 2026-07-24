"""
GlucoGuard AI - Model Training Pipeline
----------------------------------------
Loads the diabetes dataset, cleans it, engineers features, trains THREE
different classifiers, compares them on multiple metrics, and saves the
best-performing model to disk along with the preprocessing objects.

Run:
    python train_model.py
"""

import json
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

DATA_PATH = "dataset/diabetes_dataset.csv"
MODEL_DIR = "models"
IMG_DIR = "static/img"


def load_and_clean_data():
    df = pd.read_csv(DATA_PATH)

    # Drop exact duplicate rows (common issue in this Kaggle dataset)
    df = df.drop_duplicates()

    # Normalize smoking_history categories into fewer, more meaningful buckets
    df["smoking_history"] = df["smoking_history"].replace(
        {
            "not current": "former",
            "ever": "former",
            "No Info": "unknown",
        }
    )

    # Basic sanity filtering (remove impossible biological values)
    df = df[(df["age"] >= 1) & (df["age"] <= 100)]
    df = df[(df["bmi"] >= 10) & (df["bmi"] <= 70)]

    return df.reset_index(drop=True)


def build_features(df):
    gender_enc = LabelEncoder()
    smoke_enc = LabelEncoder()

    df["gender_enc"] = gender_enc.fit_transform(df["gender"])
    df["smoking_enc"] = smoke_enc.fit_transform(df["smoking_history"])

    # Engineered feature: composite metabolic risk score (novel addition,
    # not present in the reference project) — helps tree models a little
    # and gives us something extra to show in the report as a talking point
    df["glucose_hba1c_ratio"] = df["blood_glucose_level"] / (df["HbA1c_level"] * 10)

    feature_cols = [
        "gender_enc",
        "age",
        "hypertension",
        "heart_disease",
        "smoking_enc",
        "bmi",
        "HbA1c_level",
        "blood_glucose_level",
        "glucose_hba1c_ratio",
    ]

    X = df[feature_cols]
    y = df["diabetes"]

    return X, y, gender_enc, smoke_enc, feature_cols


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
        "precision": round(precision_score(y_test, preds) * 100, 2),
        "recall": round(recall_score(y_test, preds) * 100, 2),
        "f1_score": round(f1_score(y_test, preds) * 100, 2),
        "roc_auc": round(roc_auc_score(y_test, probs) * 100, 2),
    }
    return metrics, preds, probs


def main():
    print("Loading & cleaning dataset...")
    df = load_and_clean_data()
    print(f"Rows after cleaning: {len(df)}")

    X, y, gender_enc, smoke_enc, feature_cols = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.1, random_state=42
        ),
    }

    results = []
    trained_models = {}
    roc_data = {}

    for name, model in candidates.items():
        print(f"Training {name}...")
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            metrics, preds, probs = evaluate(name, model, X_test_scaled, y_test)
        else:
            model.fit(X_train, y_train)
            metrics, preds, probs = evaluate(name, model, X_test, y_test)

        results.append(metrics)
        trained_models[name] = model
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_data[name] = (fpr, tpr, metrics["roc_auc"])
        print(f"  -> Accuracy: {metrics['accuracy']}%  F1: {metrics['f1_score']}%  ROC-AUC: {metrics['roc_auc']}%")

    # Pick best model by F1-score (better for imbalanced medical data than raw accuracy)
    best = max(results, key=lambda r: r["f1_score"])
    best_name = best["model"]
    best_model = trained_models[best_name]
    print(f"\nBest model selected: {best_name}")

    # ---- Save artifacts ----
    joblib.dump(best_model, f"{MODEL_DIR}/best_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(gender_enc, f"{MODEL_DIR}/gender_encoder.pkl")
    joblib.dump(smoke_enc, f"{MODEL_DIR}/smoking_encoder.pkl")

    with open(f"{MODEL_DIR}/feature_cols.json", "w") as f:
        json.dump(feature_cols, f)

    with open(f"{MODEL_DIR}/model_info.json", "w") as f:
        json.dump({"best_model": best_name, "uses_scaler": best_name == "Logistic Regression"}, f)

    with open(f"{MODEL_DIR}/comparison_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- Visualizations for the "Model Performance" page ----
    # 1. Model comparison bar chart
    plt.figure(figsize=(7, 4.5))
    names = [r["model"] for r in results]
    accs = [r["accuracy"] for r in results]
    f1s = [r["f1_score"] for r in results]
    x = np.arange(len(names))
    plt.bar(x - 0.18, accs, width=0.36, label="Accuracy %", color="#1F6F5C")
    plt.bar(x + 0.18, f1s, width=0.36, label="F1-Score %", color="#E08E45")
    plt.xticks(x, names, rotation=10)
    plt.ylabel("Score (%)")
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{IMG_DIR}/model_comparison.png", dpi=140)
    plt.close()

    # 2. Confusion matrix for best model
    if best_name == "Logistic Regression":
        best_preds = best_model.predict(X_test_scaled)
    else:
        best_preds = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(5, 4.5))
    plt.imshow(cm, cmap="Greens")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.colorbar()
    ticks = ["No Diabetes", "Diabetes"]
    plt.xticks([0, 1], ticks)
    plt.yticks([0, 1], ticks)
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{IMG_DIR}/confusion_matrix.png", dpi=140)
    plt.close()

    # 3. ROC curves for all models
    plt.figure(figsize=(6, 5))
    colors = ["#1F6F5C", "#E08E45", "#4C5FD5"]
    for (name, (fpr, tpr, auc)), c in zip(roc_data.items(), colors):
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc}%)", color=c)
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{IMG_DIR}/roc_curve.png", dpi=140)
    plt.close()

    # 4. Feature importance (only meaningful for tree models)
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        order = np.argsort(importances)
        plt.figure(figsize=(7, 4.5))
        plt.barh(np.array(feature_cols)[order], importances[order], color="#1F6F5C")
        plt.title(f"Feature Importance - {best_name}")
        plt.tight_layout()
        plt.savefig(f"{IMG_DIR}/feature_importance.png", dpi=140)
        plt.close()

    # ---- JSON data for Chart.js (interactive charts in the web app) ----
    roc_json = {}
    for name, (fpr, tpr, auc) in roc_data.items():
        # downsample to ~40 points so the chart stays light
        idx = np.linspace(0, len(fpr) - 1, min(40, len(fpr))).astype(int)
        roc_json[name] = {
            "fpr": [round(float(v), 4) for v in np.array(fpr)[idx]],
            "tpr": [round(float(v), 4) for v in np.array(tpr)[idx]],
            "auc": auc,
        }
    with open(f"{MODEL_DIR}/roc_data.json", "w") as f:
        json.dump(roc_json, f)

    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        order = np.argsort(importances)[::-1]
        fi_json = [
            {"feature": feature_cols[i], "importance": round(float(importances[i]) * 100, 2)}
            for i in order
        ]
        with open(f"{MODEL_DIR}/feature_importance.json", "w") as f:
            json.dump(fi_json, f)

    print("\nAll artifacts saved to models/ and static/img/")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
