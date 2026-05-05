# Loan Approval Prediction System using Machine Learning

A complete Machine Learning project that predicts whether a loan application
should be approved or rejected based on applicant details.

## Project Structure

```
internProject2/
├── data/
│   └── loan_data.csv          # Dataset (614 samples)
├── output/
│   ├── eda_analysis.png       # Exploratory Data Analysis plots
│   ├── confusion_matrices.png # Confusion matrices for all models
│   ├── model_comparison.png   # Model performance comparison chart
│   ├── feature_importance.png # Random Forest feature importance
│   └── model_results.csv      # Accuracy/Precision/Recall/F1 scores
├── generate_dataset.py        # Generates the synthetic loan dataset
├── loan_prediction.py         # Main ML pipeline (training + evaluation)
├── predict_interactive.py     # Interactive prediction with user input
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Setup

```bash
pip install -r requirements.txt
```

## How to Run

### Step 1: Generate the Dataset
```bash
python generate_dataset.py
```

### Step 2: Run the Full ML Pipeline
```bash
python loan_prediction.py
```

### Step 3: Interactive Prediction (Optional)
```bash
python predict_interactive.py
```

## Dataset Features

| Feature           | Description                      | Type        |
|-------------------|----------------------------------|-------------|
| Loan_ID           | Unique loan identifier           | Categorical |
| Gender            | Male / Female                    | Categorical |
| Married           | Yes / No                         | Categorical |
| Dependents        | 0, 1, 2, 3+                     | Categorical |
| Education         | Graduate / Not Graduate          | Categorical |
| Self_Employed     | Yes / No                         | Categorical |
| ApplicantIncome   | Monthly income of applicant      | Numerical   |
| CoapplicantIncome | Monthly income of co-applicant   | Numerical   |
| LoanAmount        | Loan amount (in thousands)       | Numerical   |
| Loan_Amount_Term  | Term of loan (in days)           | Numerical   |
| Credit_History    | 1 = has history, 0 = no history  | Numerical   |
| Property_Area     | Urban / Semiurban / Rural        | Categorical |
| Loan_Status       | Y = Approved, N = Rejected       | Target      |

## Models Used

- Logistic Regression
- Decision Tree
- Random Forest
- Naive Bayes
- Support Vector Machine (SVM)

## Results

| Model               | Accuracy | Precision | Recall  | F1 Score |
|---------------------|----------|-----------|---------|----------|
| Logistic Regression | 87.80%   | 87.16%    | 98.96%  | 92.68%   |
| Decision Tree       | 86.99%   | 87.04%    | 97.92%  | 92.16%   |
| Random Forest       | 89.43%   | 88.79%    | 98.96%  | 93.60%   |
| Naive Bayes         | 89.43%   | 89.52%    | 97.92%  | 93.53%   |
| SVM                 | 89.43%   | 88.07%    | 100.00% | 93.66%   |

**Best Model: Random Forest (89.43% Accuracy)**

## Top Features (by importance)

1. Credit_History (44.01%)
2. ApplicantIncome (16.91%)
3. CoapplicantIncome (10.77%)
4. Dependents (5.41%)
5. LoanAmount (4.83%)

## Technologies

- Python 3
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
