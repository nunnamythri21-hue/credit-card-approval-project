"""
generate_dataset.py
--------------------
Generates a synthetic, realistic 'Credit Card Approval' dataset that mirrors
the well-known Kaggle "Credit Card Approval Prediction" dataset structure
(application_record.csv + credit_record.csv merged into one file).

If you already have the real dataset (from Kaggle or your project source),
SKIP this script and place your CSV at: data/credit_card_dataset.csv
with the same column names used below.

Run:
    python generate_dataset.py
Output:
    data/credit_card_dataset.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 6000  # number of applicants

genders = np.random.choice(["M", "F"], size=N, p=[0.45, 0.55])
income_types = np.random.choice(
    ["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
    size=N, p=[0.5, 0.2, 0.15, 0.1, 0.05]
)
education = np.random.choice(
    ["Higher education", "Secondary / secondary special",
     "Incomplete higher", "Lower secondary", "Academic degree"],
    size=N, p=[0.3, 0.45, 0.15, 0.07, 0.03]
)
family_status = np.random.choice(
    ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
    size=N, p=[0.55, 0.2, 0.1, 0.1, 0.05]
)
housing_type = np.random.choice(
    ["House / apartment", "With parents", "Rented apartment",
     "Municipal apartment", "Office apartment"],
    size=N, p=[0.7, 0.1, 0.1, 0.07, 0.03]
)
own_car = np.random.choice(["Y", "N"], size=N, p=[0.4, 0.6])
own_realty = np.random.choice(["Y", "N"], size=N, p=[0.6, 0.4])

annual_income = np.round(np.random.lognormal(mean=11.2, sigma=0.5, size=N), 2)
annual_income = np.clip(annual_income, 20000, 800000)

age_years = np.random.randint(21, 65, size=N)
employment_years = np.random.randint(0, 40, size=N)
# pensioners often have 0 current employment years
employment_years = np.where(income_types == "Pensioner",
                             np.random.randint(0, 2, size=N), employment_years)

children_count = np.random.choice([0, 1, 2, 3, 4], size=N, p=[0.55, 0.2, 0.15, 0.07, 0.03])
family_size = children_count + np.random.choice([1, 2], size=N, p=[0.4, 0.6])

has_phone = np.random.choice([1, 0], size=N, p=[0.6, 0.4])
has_email = np.random.choice([1, 0], size=N, p=[0.5, 0.5])
has_work_phone = np.random.choice([1, 0], size=N, p=[0.4, 0.6])

# Multi-class payment/credit STATUS code, like the real dataset's credit_record.csv:
# 0: 1-29 days past due   1: 30-59 days   2: 60-89 days   3: 90-119 days
# 4: 120-149 days         5: overdue/bad debt (worst)
# C: paid off that month  X: no loan that month
status_pool = ["C", "X", "0", "1", "2", "3", "4", "5"]
status_probs = [0.35, 0.25, 0.20, 0.08, 0.05, 0.03, 0.02, 0.02]
payment_status = np.random.choice(status_pool, size=N, p=status_probs)

# Base "risk score" driving realistic approval logic
risk_score = (
    (annual_income / annual_income.max()) * 3.0
    + (employment_years / 40) * 2.0
    - (children_count * 0.15)
    + (own_realty == "Y").astype(int) * 0.6
    + (own_car == "Y").astype(int) * 0.3
    - (family_size > 5).astype(int) * 0.5
)

# Multi-class payment status -> binary risk contribution (feature engineering step)
bad_status = {"2", "3", "4", "5"}
status_penalty = np.array([2.5 if s in bad_status else (0.5 if s in ("0", "1") else 0.0)
                            for s in payment_status])
risk_score = risk_score - status_penalty

noise = np.random.normal(0, 0.8, size=N)
final_score = risk_score + noise

# Approval threshold -> binary target (1 = Approved, 0 = Rejected)
threshold = np.percentile(final_score, 35)  # roughly 65% approval rate
target = (final_score > threshold).astype(int)

df = pd.DataFrame({
    "Gender": genders,
    "Own_Car": own_car,
    "Own_Realty": own_realty,
    "Children_Count": children_count,
    "Annual_Income": annual_income,
    "Income_Type": income_types,
    "Education_Level": education,
    "Family_Status": family_status,
    "Housing_Type": housing_type,
    "Age_Years": age_years,
    "Employment_Years": employment_years,
    "Has_Work_Phone": has_work_phone,
    "Has_Phone": has_phone,
    "Has_Email": has_email,
    "Family_Size": family_size,
    "Payment_Status": payment_status,   # multi-class -> engineered to binary in preprocessing
    "Approved": target                  # final binary label
})

# introduce a few missing values + duplicates, like real-world messy data
missing_idx = np.random.choice(df.index, size=int(0.02 * N), replace=False)
df.loc[missing_idx, "Annual_Income"] = np.nan
dup_rows = df.sample(15, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

df.to_csv("data/credit_card_dataset.csv", index=False)
print(f"Dataset generated: data/credit_card_dataset.csv  ({df.shape[0]} rows, {df.shape[1]} cols)")
print(df["Approved"].value_counts(normalize=True))
