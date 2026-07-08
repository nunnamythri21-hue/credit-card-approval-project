# Credit Card Approval Prediction System

A complete Machine Learning project that predicts whether a credit card application
will be **Approved** or **Rejected**, built with Python, scikit-learn, XGBoost, and Flask.

## Project Structure

```
project/
├── data/
│   ├── generate_dataset.py       # Creates a synthetic dataset (skip if you have real data)
│   └── credit_card_dataset.csv   # Generated dataset (created after running the script)
├── model/                        # Saved model + preprocessing artifacts (created by train_model.py)
│   ├── model.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   ├── feature_order.pkl
│   └── model_info.json
├── static/
│   ├── style.css
│   └── eda/                      # EDA plots (created by train_model.py)
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   └── history.html
├── train_model.py                # Full ML pipeline: EDA, preprocessing, training, evaluation
├── app.py                        # Flask web application
└── requirements.txt
```

## Setup

1. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Step 1 — Get the Dataset

**Option A (quick start):** generate a synthetic dataset that mirrors the real
Kaggle "Credit Card Approval Prediction" dataset structure:
```bash
python data/generate_dataset.py
```

**Option B (use real data):** download the dataset from Kaggle or your project's
source and save it as `data/credit_card_dataset.csv` with these columns:

`Gender, Own_Car, Own_Realty, Children_Count, Annual_Income, Income_Type,
Education_Level, Family_Status, Housing_Type, Age_Years, Employment_Years,
Has_Work_Phone, Has_Phone, Has_Email, Family_Size, Payment_Status, Approved`

(If your real dataset comes as two files — `application_record.csv` and
`credit_record.csv` — merge them on the applicant ID first, and derive
`Approved` from the credit record `STATUS` column: values 2/3/4/5 = high-risk/
reject, values C/X/0/1 = approve-eligible.)

## Step 2 — Train the Models

```bash
python train_model.py
```

This will:
- Run EDA and save plots to `static/eda/`
- Clean data (missing values, duplicates)
- Engineer features (multi-class payment status → binary risk flag)
- Encode categorical variables
- Split data 80/20 train/test
- Train **Logistic Regression, Decision Tree, Random Forest, and XGBoost**
- Evaluate all 4 models (accuracy, precision, recall, F1, confusion matrix)
- Save the **best-performing model** (by F1-score) plus the scaler/encoders to `model/`

## Step 3 — Run the Web App

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser. You'll get:
- **Home page** — introduction + model performance comparison
- **Check Eligibility** — input form → instant Approved/Rejected prediction with confidence %
- **Prediction History** — session log of past predictions

## Optional — IBM Watson Machine Learning Deployment

To deploy the trained model on IBM Cloud instead of running Flask locally:
1. Create an IBM Cloud account and a **Watson Machine Learning** service instance.
2. Install the Watson ML client: `pip install ibm-watson-machine-learning`
3. Push `model/model.pkl` (or retrain and export in the required format) using the
   WML Python client, following IBM's deployment guide for your service plan.
4. Update `app.py`'s prediction call to hit the WML **scoring endpoint** via REST
   instead of loading the local pickle file, using your API key and deployment URL.

(Exact steps depend on your current IBM Cloud plan/region — follow the official
IBM Watson Machine Learning Python SDK docs, since the CLI/API details change over time.)

## Notes

- The bundled `generate_dataset.py` creates **synthetic** data for development/testing
  purposes only — swap in your real dataset before drawing real conclusions.
- Re-run `train_model.py` any time you update the dataset; it will overwrite the
  saved model artifacts in `model/`.
