# GlucoGuard AI — AI-Based Diabetes Risk Screening System

An AI/ML mini-project that predicts a patient's diabetes risk from routine clinical
parameters, built with **Flask + Scikit-Learn**, with patient-named **PDF report
downloads**.

## ✨ Features

- **Patient-aware predictions** — enter patient name, age, gender along with clinical data
- **3-model comparison** — Logistic Regression, Random Forest & Gradient Boosting are
  trained and compared; the best (by F1-score) is used in production
- **Downloadable PDF report** — clinic-style report with the patient's name, risk %,
  risk category, and personalized recommendations (ReportLab)
- **BMI auto-calculator** — enter height & weight and BMI fills in automatically
- **Data Analysis dashboard** — full EDA on the training dataset (distributions,
  diabetes vs. gender/smoking/hypertension/heart-disease, correlation heatmap)
- **Model Performance dashboard** — accuracy/precision/recall/F1/ROC-AUC comparison
  table + confusion matrix, animated ROC curve and feature-importance charts
- **Custom clinical-themed UI** — hand-built HTML/CSS (no template kit), not a
  Streamlit dashboard
- **Fully offline charts** — Chart.js is bundled locally (`static/js/chart.umd.min.js`),
  so all interactive charts work with zero internet dependency

## 🗂️ Project Structure

```
GlucoGuard-AI/
├── app.py                    # Flask application & routes
├── train_model.py            # Trains & compares 3 models, saves best one
├── dataset/                  # Kaggle diabetes dataset (CSV)
├── models/                   # Saved model, scaler, encoders, metrics (generated)
├── static/
│   ├── css/style.css         # Custom clinical theme
│   └── img/                  # Auto-generated comparison charts
├── templates/                # Jinja2 HTML templates
├── utils/
│   ├── predictor.py          # Loads model, runs predictions
│   └── pdf_generator.py      # Builds the downloadable PDF report
└── requirements.txt
```

## 🚀 How to Run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model** (creates `models/` and `static/img/` charts)
   ```bash
   python train_model.py
   ```

3. **Run the app**
   ```bash
   python app.py
   ```

4. Open **http://127.0.0.1:5000** in your browser.

## 🧠 Dataset

Kaggle "Diabetes Prediction Dataset" — 100,000 patient records with 8 features
(gender, age, hypertension, heart disease, smoking history, BMI, HbA1c level,
blood glucose level) and a binary `diabetes` label.

## ⚙️ How It's Different From a Typical Streamlit Version

| | Typical version | GlucoGuard AI |
|---|---|---|
| Framework | Streamlit | Flask + custom HTML/CSS |
| Model | Single Random Forest | 3 models trained & compared (best auto-selected) |
| Patient identity | Not captured | Name, age, gender captured & shown on report |
| Report | Generic PDF | Patient-named clinical-style PDF report |

## ⚠️ Disclaimer

This is an academic project for educational purposes. It is **not** a certified
medical device and must not replace professional medical diagnosis.

## 🌍 Deploying Online (Render — free)

The project already includes `Procfile` and `gunicorn` in `requirements.txt`, so it's ready to deploy.

1. Push this project to a new **GitHub repository**.
2. Go to [render.com](https://render.com) → sign up free (no card needed) → **New +** → **Web Service**.
3. Connect your GitHub repo.
4. Configure:
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn --bind 0.0.0.0:$PORT app:app`
5. Click **Deploy**. You'll get a live URL like `https://glucoguard-ai.onrender.com`.

**Good to know (free tier):**
- The project includes a `.python-version` file pinning Python to `3.11.10` — this is required so Render installs pre-built packages for `pandas`/`numpy`/`scikit-learn` instead of trying (and failing) to compile them from source on a newer Python version. Don't delete this file.
- The service sleeps after 15 minutes of no traffic; the next visit takes ~30–60s to "wake up" — normal for free hosting, fine for a viva/demo.
- No database is used, so there's nothing to reset on redeploy — the app is fully stateless.
