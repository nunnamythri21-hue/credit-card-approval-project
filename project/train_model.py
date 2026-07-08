"""
train_model.py
--------------
Credit Card Approval Prediction - Model Training Pipeline

Steps:
1. Load dataset
2. Exploratory Data Analysis (EDA) -> saves plots to static/eda/
3. Data preprocessing & feature engineering
   - Handle missing values
   - Remove duplicates
   - Encode categorical variables
   - Convert multi-class Payment_Status into binary risk flag
4. Train/test split (80/20)
5. Train 4 classifiers: Logistic Regression, Decision Tree, Random Forest, XGBoost
6. Evaluate with accuracy, precision, recall, f1, confusion matrix
7. Select & save the best model + the fitted encoders/scaler for the Flask app

Run:
    python train_model.py
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] xgboost is not installed. Run: pip install xgboost")
    print("          Training will continue with the other 3 models.\n")

DATA_PATH = "data/credit_card_dataset.csv"
MODEL_DIR = "model"
EDA_DIR = "static/eda"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EDA_DIR, exist_ok=True)

CATEGORICAL_COLS = [
    "Gender", "Own_Car", "Own_Realty", "Income_Type",
    "Education_Level", "Family_Status", "Housing_Type"
]
NUMERIC_COLS = [
    "Children_Count", "Annual_Income", "Age_Years", "Employment_Years",
    "Has_Work_Phone", "Has_Phone", "Has_Email", "Family_Size", "Payment_Risk"
]
TARGET_COL = "Approved"

FEATURE_ORDER = CATEGORICAL_COLS + [c for c in NUMERIC_COLS if c != "Payment_Risk"] + ["Payment_Risk"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def run_eda(df):
    """Generate a few EDA plots (count plots / distribution plots)."""
    sns.set_style("whitegrid")

    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x="Approved")
    plt.title("Approval Count (0=Rejected, 1=Approved)")
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/approval_count.png", dpi=110)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.histplot(df["Annual_Income"].dropna(), kde=True, bins=40)
    plt.title("Annual Income Distribution")
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/income_distribution.png", dpi=110)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Income_Type", hue="Approved")
    plt.title("Approval by Income Type")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/approval_by_income_type.png", dpi=110)
    plt.close()

    print(f"EDA plots saved to {EDA_DIR}/")


def preprocess(df):
    """Clean data, engineer features, encode categoricals."""
    df = df.copy()

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")

    # Handle missing values
    df["Annual_Income"] = df["Annual_Income"].fillna(df["Annual_Income"].median())
    df = df.dropna(subset=[TARGET_COL])

    # Feature engineering: multi-class Payment_Status -> binary Payment_Risk
    # 2,3,4,5 = seriously past due (high risk = 1), else (C, X, 0, 1) = low risk = 0
    bad_status = {"2", "3", "4", "5"}
    df["Payment_Risk"] = df["Payment_Status"].astype(str).apply(
        lambda s: 1 if s in bad_status else 0
    )
    df = df.drop(columns=["Payment_Status"])

    # Encode categorical variables
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders


def train_and_evaluate(df):
    X = df[FEATURE_ORDER]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            use_label_encoder=False, eval_metric="logloss", random_state=42
        )

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)

        results[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "confusion_matrix": cm.tolist(),
        }
        trained_models[name] = model

        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print(classification_report(y_test, preds, target_names=["Rejected", "Approved"]))

    # Plot confusion matrix for each model
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))
    if len(models) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(res["confusion_matrix"], annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"])
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/confusion_matrices.png", dpi=110)
    plt.close()

    # Pick best model by F1 score (good balance for imbalanced approval data)
    best_name = max(results, key=lambda n: results[n]["f1_score"])
    best_model = trained_models[best_name]
    print(f"\n>>> Best model selected: {best_name} (F1 = {results[best_name]['f1_score']}) <<<")

    return best_name, best_model, scaler, results


def main():
    df = load_data()
    run_eda(df)
    df_processed, encoders = preprocess(df)
    best_name, best_model, scaler, results = train_and_evaluate(df_processed)

    # Save artifacts needed by the Flask app
    joblib.dump(best_model, f"{MODEL_DIR}/model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(encoders, f"{MODEL_DIR}/encoders.pkl")
    joblib.dump(FEATURE_ORDER, f"{MODEL_DIR}/feature_order.pkl")

    with open(f"{MODEL_DIR}/model_info.json", "w") as f:
        json.dump({"best_model": best_name, "all_results": results}, f, indent=2)

    print(f"\nSaved model.pkl, scaler.pkl, encoders.pkl, feature_order.pkl to {MODEL_DIR}/")
    print("Training complete. You can now run the Flask app: python app.py")


if __name__ == "__main__":
    main()
