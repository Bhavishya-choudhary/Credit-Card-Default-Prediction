# credit_card_default.py
"""
Credit Card Default Prediction Project
Run this file in VS Code (Python).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
import joblib
import warnings
warnings.filterwarnings("ignore")

# -------------------------------
# 1. Load Dataset
# -------------------------------
DATA_PATHS = [
    Path("UCI_Credit_Card.csv"),
    Path("default of credit card clients.xls")
]

def load_data():
    for p in DATA_PATHS:
        if p.exists():
            if p.suffix == ".csv":
                df = pd.read_csv(p)
                print(f"Loaded dataset: {p}")
                return df
            elif p.suffix in [".xls", ".xlsx"]:
                df = pd.read_excel(p, header=1)
                df = df.rename(columns={"default payment next month": "default.payment.next.month"})
                print(f"Loaded dataset: {p}")
                return df
    
    # Synthetic fallback
    rng = np.random.default_rng(42)
    n = 5000
    df = pd.DataFrame({
        "LIMIT_BAL": rng.normal(200000, 60000, n).clip(10000, 1000000),
        "AGE": rng.integers(21, 70, n),
        "SEX": rng.integers(1, 3, n),  # 1=male, 2=female
        "EDUCATION": rng.integers(1, 5, n),
        "MARRIAGE": rng.integers(1, 4, n),
        "BILL_AMT1": rng.normal(50000, 40000, n),
        "PAY_AMT1": rng.normal(20000, 20000, n),
        "default.payment.next.month": rng.integers(0, 2, n)
    })
    print("⚠️ Using synthetic dataset (real dataset not found)")
    return df

df = load_data()
print(df.head())

# -------------------------------
# 2. Data Exploration
# -------------------------------
print(df.info())
print(df["default.payment.next.month"].value_counts())

sns.countplot(x="default.payment.next.month", data=df)
plt.title("Target Distribution")
plt.show()

# -------------------------------
# 3. Preprocessing
# -------------------------------
X = df.drop(columns=["default.payment.next.month"])
y = df["default.payment.next.month"]

num_features = X.select_dtypes(include=np.number).columns.tolist()
cat_features = [c for c in X.columns if c not in num_features]

num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_features),
    ("cat", cat_transformer, cat_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# -------------------------------
# 4. Train Models
# -------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results = {}

for name, model in models.items():
    clf = Pipeline([("preprocessor", preprocessor), ("model", model)])
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    
    results[name] = {
        "Accuracy": clf.score(X_test, y_test),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }
    
    print("\n========================")
    print(f" Model: {name}")
    print("========================")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    
    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title(f"ROC Curve - {name}")
    plt.show()

# -------------------------------
# 5. Compare Models
# -------------------------------
results_df = pd.DataFrame(results).T
print("\nModel Performance:\n", results_df)

sns.barplot(data=results_df.reset_index(), x="index", y="ROC-AUC")
plt.title("ROC-AUC Comparison")
plt.xticks(rotation=20)
plt.show()

# -------------------------------
# 6. Save Best Model
# -------------------------------
best_model_name = results_df["ROC-AUC"].idxmax()
print("✅ Best Model:"),