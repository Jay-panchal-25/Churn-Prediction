import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import sys
sys.path.append("..")
from utils import load_model

st.set_page_config(page_title="Model Performance", page_icon="📊", layout="wide")
st.title("📊 Model Performance")
st.markdown("---")

model, threshold, le, feature_cols = load_model()

# ── Metrics ────────────────────────────────────────────────
st.subheader("Model Metrics")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy",        "0.8010")
col2.metric("ROC-AUC",         "0.8466")
col3.metric("Churn F1",        "0.64")
col4.metric("Optimal Threshold", f"{threshold:.3f}")

st.markdown("---")

# ── Classification Report ──────────────────────────────────
st.subheader("Classification Report")

report_data = {
    "Class"     : ["No Churn", "Churn", "Accuracy", "Macro Avg", "Weighted Avg"],
    "Precision" : [0.87, 0.62, "",      0.75,        0.81],
    "Recall"    : [0.85, 0.66, "",      0.76,        0.80],
    "F1 Score"  : [0.86, 0.64, 0.80,   0.75,        0.80],
    "Support"   : [1033, 374,  1407,    1407,        1407],
}
st.dataframe(pd.DataFrame(report_data), use_container_width=True, hide_index=True)

st.markdown("---")

# ── Feature Importance ─────────────────────────────────────
st.subheader("Top 15 Feature Importances")

feat_imp = pd.Series(model.feature_importances_, index=feature_cols)
feat_imp = feat_imp.sort_values(ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(8, 5))
feat_imp.plot(kind="barh", ax=ax, color="steelblue")
ax.set_xlabel("Importance Score")
ax.set_title("XGBoost Feature Importances")
plt.tight_layout()
st.pyplot(fig)

st.markdown("---")

# ── Best Params ────────────────────────────────────────────
st.subheader("Best Hyperparameters (from GridSearchCV)")

params = {
    "Parameter"  : ["max_depth", "learning_rate", "n_estimators", "min_child_weight",
                     "subsample", "colsample_bytree", "gamma", "scale_pos_weight"],
    "Value"      : [3, 0.05, 200, 5, 0.8, 0.8, 0.1, "1.66 (sqrt)"],
}
st.dataframe(pd.DataFrame(params), use_container_width=True, hide_index=True)
