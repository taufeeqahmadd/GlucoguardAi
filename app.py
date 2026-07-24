import io
import itertools
import json
import os

from flask import Flask, render_template, request, redirect, url_for, send_file, flash

from utils.predictor import predict_risk, MODEL_NAME
from utils.pdf_generator import generate_pdf

app = Flask(__name__)
app.secret_key = "gluco-guard-secret-key-change-in-prod"

with open("models/comparison_results.json") as f:
    COMPARISON_RESULTS = json.load(f)

with open("models/roc_data.json") as f:
    ROC_DATA = json.load(f)

FEATURE_IMPORTANCE = []
if os.path.exists("models/feature_importance.json"):
    with open("models/feature_importance.json") as f:
        FEATURE_IMPORTANCE = json.load(f)

# In-memory cache so the "Download PDF Report" link on the result page can
# regenerate the exact same report without a database. Nothing is persisted
# to disk — each assessment only lives here for the current app session.
_LAST_RESULTS_CACHE = {}
_id_counter = itertools.count(1)


@app.route("/")
def index():
    return render_template("index.html", model_name=MODEL_NAME)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html")

    form = request.form
    try:
        inputs = {
            "gender": form["gender"],
            "age": float(form["age"]),
            "hypertension": int(form["hypertension"]),
            "heart_disease": int(form["heart_disease"]),
            "smoking_history": form["smoking_history"],
            "bmi": float(form["bmi"]),
            "hba1c": float(form["hba1c"]),
            "glucose": float(form["glucose"]),
        }
        patient_name = form["patient_name"].strip() or "Anonymous Patient"
    except (KeyError, ValueError):
        flash("Please fill all fields with valid values.")
        return redirect(url_for("predict"))

    result = predict_risk(inputs)

    record_id = next(_id_counter)
    patient = {**inputs, "patient_name": patient_name, "record_id": record_id}
    _LAST_RESULTS_CACHE[record_id] = {"patient": patient, "result": result}

    return render_template("result.html", patient=patient, result=result, record_id=record_id)


@app.route("/download-report/<int:record_id>")
def download_report(record_id):
    cached = _LAST_RESULTS_CACHE.get(record_id)
    if not cached:
        return "Report not found — please run the assessment again.", 404

    patient, result = cached["patient"], cached["result"]
    pdf_bytes = generate_pdf(patient, result)
    filename = f"GlucoGuard_Report_{patient['patient_name'].replace(' ', '_')}.pdf"

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


@app.route("/model-performance")
def model_performance():
    return render_template(
        "performance.html",
        results=COMPARISON_RESULTS,
        best_model=MODEL_NAME,
        roc_data=json.dumps(ROC_DATA),
        feature_importance=json.dumps(FEATURE_IMPORTANCE),
    )


@app.route("/data-analysis")
def data_analysis():
    with open("models/eda_data.json") as f:
        eda = json.load(f)
    return render_template("data_analysis.html", eda=json.dumps(eda), stats=eda)


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
