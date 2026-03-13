import streamlit as st
import pandas as pd
import sys
sys.path.append("..")
from utils import load_model, predict_single, preprocess_input

st.set_page_config(page_title="Single Prediction", page_icon="🔍", layout="wide")
st.title("🔍 Single Customer Prediction")
st.markdown("---")

model, threshold, encoders, feature_cols = load_model()

st.subheader("Enter Customer Details")

col1, col2, col3 = st.columns(3)

with col1:
    gender          = st.selectbox("Gender",           ["Male", "Female"])
    senior_citizen  = st.selectbox("Senior Citizen",   ["No", "Yes"])
    partner         = st.selectbox("Partner",           ["No", "Yes"])
    dependents      = st.selectbox("Dependents",        ["No", "Yes"])
    tenure          = st.slider("Tenure (Months)",      0, 72, 12)
    phone_service   = st.selectbox("Phone Service",     ["No", "Yes"])
    multiple_lines  = st.selectbox("Multiple Lines",    ["No", "Yes", "No phone service"])

with col2:
    internet_service   = st.selectbox("Internet Service",    ["DSL", "Fiber optic", "No"])
    online_security    = st.selectbox("Online Security",     ["No", "Yes", "No internet service"])
    online_backup      = st.selectbox("Online Backup",       ["No", "Yes", "No internet service"])
    device_protection  = st.selectbox("Device Protection",   ["No", "Yes", "No internet service"])
    tech_support       = st.selectbox("Tech Support",        ["No", "Yes", "No internet service"])
    streaming_tv       = st.selectbox("Streaming TV",        ["No", "Yes", "No internet service"])
    streaming_movies   = st.selectbox("Streaming Movies",    ["No", "Yes", "No internet service"])

with col3:
    contract          = st.selectbox("Contract",         ["Month-to-month", "One year", "Two year"])
    paperless_billing = st.selectbox("Paperless Billing",["Yes", "No"])
    payment_method    = st.selectbox("Payment Method",   [
                            "Electronic check", "Mailed check",
                            "Bank transfer (automatic)", "Credit card (automatic)"
                        ])
    monthly_charges   = st.number_input("Monthly Charges ($)",  0.0, 200.0, 65.0)
    total_charges     = st.number_input("Total Charges ($)",     0.0, 10000.0, 500.0)

st.markdown("---")

if st.button("🔮 Predict", use_container_width=True):

    input_data = {
        "Gender"            : [gender],
        "Senior Citizen"    : [1 if senior_citizen == "Yes" else 0],
        "Partner"           : [partner],
        "Dependents"        : [dependents],
        "Tenure Months"     : [tenure],
        "Phone Service"     : [phone_service],
        "Multiple Lines"    : [multiple_lines],
        "Internet Service"  : [internet_service],
        "Online Security"   : [online_security],
        "Online Backup"     : [online_backup],
        "Device Protection" : [device_protection],
        "Tech Support"      : [tech_support],
        "Streaming TV"      : [streaming_tv],
        "Streaming Movies"  : [streaming_movies],
        "Contract"          : [contract],
        "Paperless Billing" : [paperless_billing],
        "Payment Method"    : [payment_method],
        "Monthly Charges"   : [monthly_charges],
        "Total Charges"     : [total_charges],
    }

    input_df = pd.DataFrame(input_data)

    # Encode categorical columns using saved label encoder
# new - correct
    for col in input_df.select_dtypes(include="object").columns:
        if col in encoders:
            input_df[col] = encoders[col].transform(input_df[col])

    input_df = preprocess_input(input_df, feature_cols)

    prediction, proba = predict_single(model, threshold, input_df)

    st.markdown("---")
    st.subheader("Prediction Result")

    col_a, col_b = st.columns(2)

    with col_a:
        if prediction == 1:
            st.error(f"⚠️ This customer WILL CHURN")
        else:
            st.success(f"✅ This customer will NOT churn")

    with col_b:
        st.metric("Churn Probability", f"{proba:.2%}")
        st.metric("Threshold Used",    f"{threshold:.3f}")
