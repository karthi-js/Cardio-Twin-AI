# ================================================
# CARDIO TWIN AI — Training Pipeline  (final.py)
# ================================================
# Run this once to regenerate:
#   model.pkl, scaler.pkl, model_columns.pkl
# ================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from xgboost import XGBClassifier

# ── 1. Load ──────────────────────────────────────
df = pd.read_csv("cardio_train.csv", sep=";")
print("Original shape:", df.shape)

# ── 2. Clean ─────────────────────────────────────
df.drop(columns=["id"], inplace=True)
df["age"] = (df["age"] / 365).astype(int)       # days → years
df["BMI"] = df["weight"] / ((df["height"] / 100) ** 2)

# Remove unrealistic blood pressure readings
df = df[(df["ap_hi"] >= 80)  & (df["ap_hi"] <= 200)]
df = df[(df["ap_lo"] >= 60)  & (df["ap_lo"] <= 120)]
df = df[df["ap_hi"] > df["ap_lo"]]

# ⚠️  Dataset encodes gender as 1=Female, 2=Male
#     Convert to  0=Female, 1=Male  so it matches the frontend dropdown
df["gender"] = df["gender"].map({1: 0, 2: 1})

print("After cleaning:", df.shape)

# ── 3. Encode ────────────────────────────────────
df = pd.get_dummies(df, columns=["cholesterol", "gluc"], drop_first=True)

# ── 4. Split ─────────────────────────────────────
X = df.drop("cardio", axis=1)
y = df["cardio"]

# ✅ Save the exact column order — server MUST use this same order
joblib.dump(list(X.columns), "model_columns.pkl")
print("Saved column order:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── 5. Scaler (kept for reference / logistic regression) ──
scaler = StandardScaler()
scaler.fit(X_train)
joblib.dump(scaler, "scaler.pkl")

# ── 6. XGBoost (tree-based — does NOT need scaling) ──────
xgb = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    eval_metric="logloss"
)
xgb.fit(X_train, y_train)

y_pred = xgb.predict(X_test)
y_prob = xgb.predict_proba(X_test)[:, 1]

print("\n===== XGBoost Results =====")
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_prob), 4))
print(classification_report(y_test, y_pred))

# ── 7. Save ──────────────────────────────────────
joblib.dump(xgb, "model.pkl")
print("✅ Saved: model.pkl   scaler.pkl   model_columns.pkl")
