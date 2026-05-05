"""
=============================================================
  Loan Approval Prediction System using Machine Learning
=============================================================
  Author  : ML Project
  Purpose : Predict loan approval (Approved/Rejected) using
            multiple ML algorithms with full EDA and evaluation.
=============================================================
"""

# ── 1. Import Libraries ──────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix, classification_report)

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")
plt.rcParams.update({'figure.dpi': 120, 'font.size': 10})

os.makedirs("output", exist_ok=True)

print("=" * 60)
print("   LOAN APPROVAL PREDICTION SYSTEM")
print("   Using Machine Learning")
print("=" * 60)


# ── 2. Load Dataset ──────────────────────────────────────
print("\n[Step 1] Loading dataset...")
df = pd.read_csv("data/loan_data.csv")
print(f"  -> Shape: {df.shape[0]} rows x {df.shape[1]} columns")
print(f"\nColumn names:\n  {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head().to_string(index=False))

print(f"\nDataset Info:")
print(f"  Approved (Y): {(df['Loan_Status']=='Y').sum()}")
print(f"  Rejected (N): {(df['Loan_Status']=='N').sum()}")


# ── 3. Data Preprocessing ────────────────────────────────
print("\n" + "=" * 60)
print("[Step 2] Data Preprocessing")
print("=" * 60)

# 3a. Check missing values
print("\nMissing values BEFORE cleaning:")
missing = df.isnull().sum()
print(missing[missing > 0].to_string())

# 3b. Handle missing values
# Categorical: fill with mode (use direct assignment for reliability)
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    df[col] = df[col].fillna(df[col].mode()[0])

# Numerical: fill with median
for col in ['LoanAmount', 'Loan_Amount_Term', 'Credit_History']:
    df[col] = df[col].fillna(df[col].median())

print("\nMissing values AFTER cleaning:")
remaining = df.isnull().sum().sum()
print(f"  Total: {remaining}")
assert remaining == 0, f"ERROR: {remaining} missing values remain!"

# 3c. Encode categorical variables
print("\nEncoding categorical variables...")
le = LabelEncoder()

# Store mappings for display
encode_map = {}
cat_cols = ['Gender', 'Married', 'Dependents', 'Education',
            'Self_Employed', 'Property_Area', 'Loan_Status']

for col in cat_cols:
    df[col] = le.fit_transform(df[col])
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    encode_map[col] = mapping
    print(f"  {col}: {mapping}")

# Drop Loan_ID (not useful for prediction)
df.drop('Loan_ID', axis=1, inplace=True)

print(f"\nPreprocessed dataset shape: {df.shape}")
print(df.head().to_string(index=False))


# ── 4. Exploratory Data Analysis (EDA) ───────────────────
print("\n" + "=" * 60)
print("[Step 3] Exploratory Data Analysis (EDA)")
print("=" * 60)

# 4a. Loan Status Distribution
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Loan Approval - Exploratory Data Analysis",
             fontsize=16, fontweight='bold', y=1.02)

# Plot 1: Target distribution
colors = ['#e74c3c', '#2ecc71']
df['Loan_Status'].value_counts().plot(
    kind='bar', ax=axes[0, 0], color=colors)
axes[0, 0].set_title("Loan Status Distribution")
axes[0, 0].set_xticklabels(['Rejected (0)', 'Approved (1)'], rotation=0)
axes[0, 0].set_ylabel("Count")

# Plot 2: Income vs Loan Status
sns.boxplot(x='Loan_Status', y='ApplicantIncome', data=df,
            ax=axes[0, 1], palette=colors)
axes[0, 1].set_title("Income vs Loan Status")
axes[0, 1].set_xticklabels(['Rejected', 'Approved'])

# Plot 3: Credit History vs Loan Status
ct = pd.crosstab(df['Credit_History'], df['Loan_Status'])
ct.plot(kind='bar', ax=axes[0, 2], color=colors, stacked=True)
axes[0, 2].set_title("Credit History vs Loan Status")
axes[0, 2].set_xticklabels(['No History (0)', 'Has History (1)'], rotation=0)
axes[0, 2].legend(['Rejected', 'Approved'])

# Plot 4: Education vs Loan Status
ct2 = pd.crosstab(df['Education'], df['Loan_Status'])
ct2.plot(kind='bar', ax=axes[1, 0], color=colors)
axes[1, 0].set_title("Education vs Loan Status")
axes[1, 0].set_xticklabels(['Graduate', 'Not Graduate'], rotation=0)
axes[1, 0].legend(['Rejected', 'Approved'])

# Plot 5: Loan Amount Distribution
sns.histplot(df['LoanAmount'], bins=30, ax=axes[1, 1],
             color='#3498db', kde=True)
axes[1, 1].set_title("Loan Amount Distribution")

# Plot 6: Correlation Heatmap
corr = df.corr(numeric_only=True)
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn',
            ax=axes[1, 2], cbar_kws={'shrink': 0.8},
            linewidths=0.5, vmin=-1, vmax=1)
axes[1, 2].set_title("Feature Correlation")

plt.tight_layout()
plt.savefig("output/eda_analysis.png", bbox_inches='tight')
plt.close()
print("  -> EDA plots saved to: output/eda_analysis.png")


# ── 5. Feature Selection ─────────────────────────────────
print("\n" + "=" * 60)
print("[Step 4] Feature Selection")
print("=" * 60)

X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

print(f"  Features ({X.shape[1]}): {list(X.columns)}")
print(f"  Target: Loan_Status")

# Normalize numerical features
scaler = StandardScaler()
num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
X[num_cols] = scaler.fit_transform(X[num_cols])

print(f"\n  Normalized columns: {num_cols}")


# ── 6. Train-Test Split ──────────────────────────────────
print("\n" + "=" * 60)
print("[Step 5] Train-Test Split (80/20)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

print(f"  Training set: {X_train.shape[0]} samples")
print(f"  Testing set : {X_test.shape[0]} samples")


# ── 7. Model Training & Evaluation ───────────────────────
print("\n" + "=" * 60)
print("[Step 6] Model Training & Evaluation")
print("=" * 60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "Naive Bayes":         GaussianNB(),
    "SVM":                 SVC(kernel='rbf', random_state=42),
}

results = {}
predictions = {}

print(f"\n{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1 Score':>10}")
print("-" * 68)

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    results[name] = {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1}
    predictions[name] = y_pred

    print(f"  {name:<23} {acc:>9.2%} {prec:>10.2%} {rec:>9.2%} {f1:>9.2%}")


# ── 8. Find Best Model ───────────────────────────────────
best_name = max(results, key=lambda k: results[k]['Accuracy'])
best_acc = results[best_name]['Accuracy']
print(f"\n  ** Best Model: {best_name} (Accuracy: {best_acc:.2%}) **")


# ── 9. Confusion Matrices ────────────────────────────────
print("\n" + "=" * 60)
print("[Step 7] Confusion Matrices")
print("=" * 60)

fig, axes = plt.subplots(1, 5, figsize=(22, 4))
fig.suptitle("Confusion Matrices for All Models",
             fontsize=14, fontweight='bold')

for idx, (name, y_pred) in enumerate(predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                ax=axes[idx], cbar=False,
                xticklabels=['Rejected', 'Approved'],
                yticklabels=['Rejected', 'Approved'])
    axes[idx].set_title(name, fontsize=9)
    axes[idx].set_ylabel('Actual' if idx == 0 else '')
    axes[idx].set_xlabel('Predicted')

plt.tight_layout()
plt.savefig("output/confusion_matrices.png", bbox_inches='tight')
plt.close()
print("  -> Saved to: output/confusion_matrices.png")


# ── 10. Model Comparison Bar Chart ───────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
res_df = pd.DataFrame(results).T
colors_bar = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
res_df.plot(kind='bar', ax=ax, color=colors_bar, width=0.7)
ax.set_title("Model Performance Comparison", fontsize=14, fontweight='bold')
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha='right')
ax.legend(loc='lower right')

for container in ax.containers:
    ax.bar_label(container, fmt='%.2f', fontsize=7, padding=2)

plt.tight_layout()
plt.savefig("output/model_comparison.png", bbox_inches='tight')
plt.close()
print("  -> Model comparison saved to: output/model_comparison.png")


# ── 11. Feature Importance (Random Forest) ───────────────
print("\n" + "=" * 60)
print("[Step 8] Feature Importance (Random Forest)")
print("=" * 60)

rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
importances.plot(kind='barh', ax=ax, color='#3498db')
ax.set_title("Feature Importance (Random Forest)", fontsize=14, fontweight='bold')
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("output/feature_importance.png", bbox_inches='tight')
plt.close()

print("  Top 5 features:")
for feat, imp in importances.tail(5).iloc[::-1].items():
    print(f"    {feat}: {imp:.4f}")
print("  -> Saved to: output/feature_importance.png")


# ── 12. Detailed Report for Best Model ───────────────────
print("\n" + "=" * 60)
print(f"[Step 9] Classification Report - {best_name}")
print("=" * 60)
print(classification_report(y_test, predictions[best_name],
                            target_names=['Rejected', 'Approved']))


# ── 13. Sample Predictions ───────────────────────────────
print("=" * 60)
print("[Step 10] Sample Predictions")
print("=" * 60)

best_model = models[best_name]
sample_indices = X_test.index[:10]
sample_preds = best_model.predict(X_test.iloc[:10])

print(f"\nUsing: {best_name}\n")
print(f"  {'#':<4} {'Actual':<12} {'Predicted':<12} {'Match':<8}")
print("  " + "-" * 38)
for i, (idx, pred) in enumerate(zip(sample_indices, sample_preds)):
    actual = y_test.loc[idx]
    status_act = "Approved" if actual == 1 else "Rejected"
    status_pred = "Approved" if pred == 1 else "Rejected"
    match = "Yes" if actual == pred else "No"
    print(f"  {i+1:<4} {status_act:<12} {status_pred:<12} {match:<8}")


# ── 14. Save Results ─────────────────────────────────────
res_df.to_csv("output/model_results.csv")
print(f"\n  -> Results saved to: output/model_results.csv")


# ── FINAL SUMMARY ────────────────────────────────────────
print("\n" + "=" * 60)
print("   PROJECT COMPLETE!")
print("=" * 60)
print(f"""
  Dataset       : data/loan_data.csv ({df.shape[0]} samples)
  Best Model    : {best_name}
  Best Accuracy : {best_acc:.2%}
  
  Output Files:
    - output/eda_analysis.png
    - output/confusion_matrices.png
    - output/model_comparison.png
    - output/feature_importance.png
    - output/model_results.csv
""")
print("=" * 60)
