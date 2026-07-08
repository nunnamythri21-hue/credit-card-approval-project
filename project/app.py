"""
app.py
------
Flask web application for the Credit Card Approval Prediction System.

Routes:
    /            Home page (dashboard / introduction)
    /predict     Input form (GET) + prediction handling (POST)
    /history     Shows past predictions made in this session

Run:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import json
from datetime import datetime

import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session

app = Flask(__name__)
app.secret_key = "credit-card-approval-secret-key"  # change this in production

MODEL_DIR = "model"

# ---- Load trained artifacts at startup ----
model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
feature_order = joblib.load(os.path.join(MODEL_DIR, "feature_order.pkl"))

with open(os.path.join(MODEL_DIR, "model_info.json")) as f:
    model_info = json.load(f)

CATEGORICAL_OPTIONS = {
    "Gender": ["M", "F"],
    "Own_Car": ["Y", "N"],
    "Own_Realty": ["Y", "N"],
    "Income_Type": ["Working", "Commercial associate", "Pensioner",
                    "State servant", "Student"],
    "Education_Level": ["Higher education", "Secondary / secondary special",
                         "Incomplete higher", "Lower secondary", "Academic degree"],
    "Family_Status": ["Married", "Single / not married", "Civil marriage",
                       "Separated", "Widow"],
    "Housing_Type": ["House / apartment", "With parents", "Rented apartment",
                      "Municipal apartment", "Office apartment"],
}


def build_feature_vector(form):
    """Convert form input into the exact feature vector the model expects."""
    row = {}

    for col in CATEGORICAL_OPTIONS:
        raw_value = form.get(col)
        le = encoders[col]
        # Guard against unseen categories
        if raw_value not in le.classes_:
            raw_value = le.classes_[0]
        row[col] = le.transform([raw_value])[0]

    row["Children_Count"] = int(form.get("Children_Count", 0))
    row["Annual_Income"] = float(form.get("Annual_Income", 0))
    row["Age_Years"] = int(form.get("Age_Years", 30))
    row["Employment_Years"] = int(form.get("Employment_Years", 0))
    row["Has_Work_Phone"] = int(form.get("Has_Work_Phone", 0))
    row["Has_Phone"] = int(form.get("Has_Phone", 0))
    row["Has_Email"] = int(form.get("Has_Email", 0))
    row["Family_Size"] = int(form.get("Family_Size", 1))

    # Payment_Risk: derived from a simple yes/no "past-due history" checkbox
    row["Payment_Risk"] = 1 if form.get("Has_Past_Due_History") == "yes" else 0

    import pandas as pd
    ordered_values = {col: row[col] for col in feature_order}
    return pd.DataFrame([ordered_values], columns=feature_order)


@app.route("/")
def home():
    return render_template("index.html", model_info=model_info)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", options=CATEGORICAL_OPTIONS, result=None)

    # POST: run prediction
    try:
        features = build_feature_vector(request.form)
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]

        proba = None
        if hasattr(model, "predict_proba"):
            proba = round(float(model.predict_proba(features_scaled)[0][1]) * 100, 2)

        result = {
            "decision": "Approved" if prediction == 1 else "Rejected",
            "confidence": proba,
            "applicant_summary": {
                "Gender": request.form.get("Gender"),
                "Income Type": request.form.get("Income_Type"),
                "Annual Income": request.form.get("Annual_Income"),
                "Employment Years": request.form.get("Employment_Years"),
                "Education": request.form.get("Education_Level"),
            },
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        # Store prediction history in session
        history = session.get("history", [])
        history.insert(0, result)
        session["history"] = history[:20]  # keep last 20

        return render_template("predict.html", options=CATEGORICAL_OPTIONS, result=result)

    except Exception as e:
        error = f"Something went wrong while processing your input: {e}"
        return render_template("predict.html", options=CATEGORICAL_OPTIONS, result=None, error=error)


@app.route("/history")
def history():
    return render_template("history.html", history=session.get("history", []))


@app.route("/clear-history")
def clear_history():
    session["history"] = []
    return redirect(url_for("history"))


if __name__ == "__main__":
    app.run(debug=True)
