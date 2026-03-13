import os
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, precision_recall_curve
from xgboost import XGBClassifier

# ── Load Data ──────────────────────────────────────────────
df = pd.read_excel("Datasets/Telco_customer_churn.xlsx")

# ── Drop unnecessary and leakage columns ───────────────────
cols_to_drop = [
    "CustomerID", "Count", "Country", "State", "City",
    "Zip Code", "Lat Long", "Latitude", "Longitude",
    "Churn Label", "Churn Score", "CLTV", "Churn Reason"
]
df = df.drop(columns=cols_to_drop)

# ── Preprocessing ──────────────────────────────────────────
df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
df = df.dropna()

# Encode categorical columns
encoders = {}
for col in df.select_dtypes(include="object").columns:
    enc = LabelEncoder()
    df[col] = enc.fit_transform(df[col])
    encoders[col] = enc  # save each column's encoder separately

# ── Split ──────────────────────────────────────────────────
X = df.drop("Churn Value", axis=1)
y = df["Churn Value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train ──────────────────────────────────────────────────
neg   = (y_train == 0).sum()
pos   = (y_train == 1).sum()
scale = np.sqrt(neg / pos)

param_grid = {
    "max_depth"        : [3, 4, 5],
    "learning_rate"    : [0.01, 0.05, 0.1],
    "n_estimators"     : [100, 200],
    "min_child_weight" : [1, 3, 5],
}

xgb_base = XGBClassifier(
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    scale_pos_weight=scale,
    eval_metric="logloss",
    random_state=42,
)

grid = GridSearchCV(xgb_base, param_grid, cv=5, scoring="roc_auc", n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

xgb = grid.best_estimator_

# ── Evaluate ───────────────────────────────────────────────
y_pred  = xgb.predict(X_test)
y_proba = xgb.predict_proba(X_test)[:, 1]

precision_arr, recall_arr, thresholds = precision_recall_curve(y_test, y_proba)
f1_scores     = 2 * (precision_arr * recall_arr) / (precision_arr + recall_arr + 1e-9)
best_threshold = thresholds[f1_scores.argmax()]

y_pred_tuned = (y_proba >= best_threshold).astype(int)

print(f"Best Params    : {grid.best_params_}")
print(f"Optimal Threshold : {best_threshold:.3f}")
print(f"\nAccuracy : {accuracy_score(y_test, y_pred_tuned):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
print(classification_report(y_test, y_pred_tuned, target_names=["No Churn", "Churn"]))

# ── Save Model ─────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(xgb,               "model/churn_model.pkl")
joblib.dump(best_threshold,    "model/best_threshold.pkl")
joblib.dump(encoders,          "model/encoders.pkl")       # dict of encoders
joblib.dump(X.columns.tolist(),"model/feature_columns.pkl")

print("Model saved in model/ folder!")