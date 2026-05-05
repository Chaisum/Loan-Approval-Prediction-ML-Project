"""
=============================================================
  Loan Approval Prediction - Interactive User Input
=============================================================
  This script lets users enter applicant details and get
  a loan approval prediction using the trained model.
=============================================================
"""

import pandas as pd
import numpy as np
import warnings
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings('ignore')


def train_model():
    """Train the model and return it along with preprocessing objects."""
    df = pd.read_csv("data/loan_data.csv")

    # Handle missing values
    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
        df[col] = df[col].fillna(df[col].mode()[0])
    for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
        df[col] = df[col].fillna(df[col].median())

    # Encode categorical variables
    encoders = {}
    cat_cols = ['Gender', 'Married', 'Dependents', 'Education',
                'Self_Employed', 'Property_Area', 'Loan_Status']
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    df.drop('Loan_ID', axis=1, inplace=True)

    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']

    scaler = StandardScaler()
    num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
    X[num_cols] = scaler.fit_transform(X[num_cols])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    from sklearn.metrics import accuracy_score
    acc = accuracy_score(y_test, model.predict(X_test))

    return model, encoders, scaler, num_cols, X.columns, acc


def get_user_input():
    """Collect applicant details from user."""
    print("\n" + "=" * 55)
    print("  ENTER APPLICANT DETAILS")
    print("=" * 55)

    print("\n  Gender:")
    print("    1. Male")
    print("    2. Female")
    g = input("    Enter choice (1/2): ").strip()
    gender = "Male" if g == "1" else "Female"

    print("\n  Married:")
    print("    1. Yes")
    print("    2. No")
    m = input("    Enter choice (1/2): ").strip()
    married = "Yes" if m == "1" else "No"

    print("\n  Dependents:")
    print("    0, 1, 2, or 3+")
    dep = input("    Enter value: ").strip()
    if dep not in ["0", "1", "2", "3+"]:
        dep = "0"

    print("\n  Education:")
    print("    1. Graduate")
    print("    2. Not Graduate")
    e = input("    Enter choice (1/2): ").strip()
    education = "Graduate" if e == "1" else "Not Graduate"

    print("\n  Self Employed:")
    print("    1. Yes")
    print("    2. No")
    se = input("    Enter choice (1/2): ").strip()
    self_emp = "Yes" if se == "1" else "No"

    income = float(input("\n  Applicant Income (e.g. 5000): "))
    co_income = float(input("  Coapplicant Income (e.g. 2000): "))
    loan_amt = float(input("  Loan Amount (in thousands, e.g. 150): "))
    loan_term = float(input("  Loan Term (in days, e.g. 360): "))

    print("\n  Credit History:")
    print("    1. Has credit history")
    print("    0. No credit history")
    ch = float(input("    Enter (0/1): ").strip())

    print("\n  Property Area:")
    print("    1. Urban")
    print("    2. Semiurban")
    print("    3. Rural")
    pa = input("    Enter choice (1/2/3): ").strip()
    prop = {"1": "Urban", "2": "Semiurban", "3": "Rural"}.get(pa, "Urban")

    return {
        'Gender': gender, 'Married': married, 'Dependents': dep,
        'Education': education, 'Self_Employed': self_emp,
        'ApplicantIncome': income, 'CoapplicantIncome': co_income,
        'LoanAmount': loan_amt, 'Loan_Amount_Term': loan_term,
        'Credit_History': ch, 'Property_Area': prop,
    }


def predict_loan(model, encoders, scaler, num_cols, feature_cols, user_data):
    """Predict loan approval for given user data."""
    row = {}
    cat_encode = ['Gender', 'Married', 'Dependents', 'Education',
                  'Self_Employed', 'Property_Area']

    for col in cat_encode:
        le = encoders[col]
        val = user_data[col]
        if val in le.classes_:
            row[col] = le.transform([val])[0]
        else:
            row[col] = 0

    row['ApplicantIncome'] = user_data['ApplicantIncome']
    row['CoapplicantIncome'] = user_data['CoapplicantIncome']
    row['LoanAmount'] = user_data['LoanAmount']
    row['Loan_Amount_Term'] = user_data['Loan_Amount_Term']
    row['Credit_History'] = user_data['Credit_History']

    input_df = pd.DataFrame([row], columns=feature_cols)
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]

    return prediction, proba


def main():
    print("=" * 55)
    print("  LOAN APPROVAL PREDICTION SYSTEM")
    print("  Interactive Mode")
    print("=" * 55)

    print("\n  Training model... please wait...")
    model, encoders, scaler, num_cols, feat_cols, acc = train_model()
    print(f"  Model trained! (Accuracy: {acc:.2%})")

    while True:
        user_data = get_user_input()
        prediction, proba = predict_loan(
            model, encoders, scaler, num_cols, feat_cols, user_data)

        print("\n" + "=" * 55)
        print("  PREDICTION RESULT")
        print("=" * 55)

        if prediction == 1:
            print("\n    LOAN APPROVED!")
        else:
            print("\n    LOAN REJECTED")

        print(f"\n    Confidence:")
        print(f"      Rejection probability : {proba[0]:.1%}")
        print(f"      Approval probability  : {proba[1]:.1%}")

        print("\n  Applicant Summary:")
        for k, v in user_data.items():
            print(f"    {k:<20}: {v}")

        print("\n" + "=" * 55)
        again = input("\n  Predict another? (y/n): ").strip().lower()
        if again != 'y':
            print("\n  Thank you for using the Loan Prediction System!")
            break


if __name__ == "__main__":
    main()
