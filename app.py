import streamlit as st

st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Telco Customer Churn Prediction")
st.markdown("---")

st.markdown("""
### Welcome!
This app predicts whether a customer is likely to churn using an XGBoost model
trained on the IBM Telco Customer Churn dataset.

**Model Performance:**
- ✅ Accuracy  : 0.80
- ✅ ROC-AUC   : 0.85
- ✅ Churn F1  : 0.64

---

### Navigate using the sidebar:
| Page | Description |
|---|---|
| 🔍 Single Prediction | Predict churn for one customer |
| 📂 Bulk Prediction   | Upload CSV and predict for multiple customers |
| 📊 Model Performance | View model metrics and feature importance |
""")
