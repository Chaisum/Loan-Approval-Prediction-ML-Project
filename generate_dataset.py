"""
=============================================================
  Loan Approval Prediction System - Dataset Generator
=============================================================
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
NUM = 614

def wchoice(opts, wts, n):
    return np.random.choice(opts, size=n, p=wts)

loan_ids = [f"LP{str(i).zfill(4)}" for i in range(1, NUM + 1)]
gender = wchoice(["Male", "Female"], [0.80, 0.20], NUM)
married = wchoice(["Yes", "No"], [0.65, 0.35], NUM)
dependents = wchoice(["0", "1", "2", "3+"], [0.35, 0.25, 0.25, 0.15], NUM)
education = wchoice(["Graduate", "Not Graduate"], [0.78, 0.22], NUM)
self_employed = wchoice(["Yes", "No"], [0.14, 0.86], NUM)

app_income = np.clip(np.random.lognormal(8.3, 0.7, NUM).astype(int), 1500, 81000)
coapp_income = np.where(
    married == "Yes",
    np.clip(np.random.lognormal(7.0, 1.0, NUM).astype(int), 0, 42000),
    np.random.choice([0, 500, 1000, 1500], NUM, p=[0.6, 0.2, 0.1, 0.1])
)

loan_amt = np.clip((app_income * np.random.uniform(0.5, 4.0, NUM) / 1000).astype(int), 9, 700)
loan_term = wchoice([360,180,480,300,240,120,84,60,36,12],
                     [0.70,0.10,0.05,0.04,0.03,0.03,0.02,0.01,0.01,0.01], NUM)
credit_hist = wchoice([1.0, 0.0], [0.84, 0.16], NUM)
prop_area = wchoice(["Urban", "Semiurban", "Rural"], [0.33, 0.38, 0.29], NUM)

# Generate target based on realistic rules
status = []
for i in range(NUM):
    sc = 0
    if credit_hist[i] == 1.0: sc += 40
    if app_income[i] > 5000: sc += 15
    if app_income[i] > 10000: sc += 10
    if education[i] == "Graduate": sc += 10
    if married[i] == "Yes": sc += 5
    tot = app_income[i] + coapp_income[i]
    if tot > 0 and (loan_amt[i] * 1000 / tot) < 3: sc += 10
    if prop_area[i] == "Semiurban": sc += 5
    sc += np.random.randint(-15, 15)
    status.append("Y" if sc >= 45 else "N")

# Add some missing values
def add_na(arr, frac):
    s = pd.Series(arr.copy() if hasattr(arr, 'copy') else list(arr))
    mask = np.random.random(len(s)) < frac
    s[mask] = np.nan
    return s

df = pd.DataFrame({
    "Loan_ID": loan_ids, "Gender": add_na(gender, 0.02),
    "Married": add_na(married, 0.01), "Dependents": add_na(dependents, 0.02),
    "Education": education, "Self_Employed": add_na(self_employed, 0.05),
    "ApplicantIncome": app_income, "CoapplicantIncome": coapp_income,
    "LoanAmount": add_na(loan_amt.astype(float), 0.04),
    "Loan_Amount_Term": add_na(loan_term.astype(float), 0.02),
    "Credit_History": add_na(credit_hist, 0.08),
    "Property_Area": prop_area, "Loan_Status": status,
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/loan_data.csv", index=False)

print("=" * 55)
print("  Dataset generated successfully!")
print("=" * 55)
print(f"  File      : data/loan_data.csv")
print(f"  Samples   : {len(df)}")
print(f"  Features  : {len(df.columns) - 1} + Target")
print(f"  Approved  : {(df['Loan_Status']=='Y').sum()} ({(df['Loan_Status']=='Y').mean()*100:.1f}%)")
print(f"  Rejected  : {(df['Loan_Status']=='N').sum()} ({(df['Loan_Status']=='N').mean()*100:.1f}%)")
print("=" * 55)
print("\nFirst 5 rows:\n")
print(df.head().to_string(index=False))
