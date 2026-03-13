import streamlit as st
import pandas as pd
import sys
sys.path.append("..")
from utils import load_model, predict_bulk, preprocess_input

st.set_page_config(page_title="Bulk Prediction", page_icon="📂", layout="wide")
st.title("📂 Bulk Customer Prediction")
st.markdown("---")

model, threshold, encoders, feature_cols = load_model()

st.info("Upload a CSV file with customer data. Make sure columns match the training dataset.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head(), use_container_width=True)
    st.write(f"Total rows: {len(df)}")

    # Drop leakage columns if present
    leak_cols = ["CustomerID", "Churn Label", "Churn Score", "CLTV", "Churn Reason",
                 "Count", "Country", "State", "City", "Zip Code",
                 "Lat Long", "Latitude", "Longitude", "Churn Value"]
    df = df.drop(columns=[c for c in leak_cols if c in df.columns])

    # Fix Total Charges
    if "Total Charges" in df.columns:
        df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
        df = df.dropna()

    # Encode categorical columns using saved encoders dict
    for col in df.select_dtypes(include="object").columns:
        if col in encoders:
            df[col] = encoders[col].transform(df[col])

    df = preprocess_input(df, feature_cols)

    if st.button("🔮 Predict All", use_container_width=True):
        predictions, probas = predict_bulk(model, threshold, df)

        df["Churn Probability"] = (probas * 100).round(2)
        df["Prediction"]        = ["WILL CHURN ⚠️" if p == 1 else "WILL NOT CHURN ✅"
                                    for p in predictions]

        st.markdown("---")
        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Customers",  len(df))
        col2.metric("Will Churn",       int(predictions.sum()))
        col3.metric("Will Not Churn",   int((predictions == 0).sum()))

        st.dataframe(df[["Churn Probability", "Prediction"]].join(
            df.drop(columns=["Churn Probability", "Prediction"])),
            use_container_width=True
        )

        # Download results
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Results as CSV",
            data=csv,
            file_name="churn_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )