import streamlit as st
import joblib
import pandas as pd

@st.cache_resource
def load_model():
    model        = joblib.load("model/churn_model.pkl")
    threshold    = joblib.load("model/best_threshold.pkl")
    encoders     = joblib.load("model/encoders.pkl")       # dict now
    feature_cols = joblib.load("model/feature_columns.pkl")
    return model, threshold, encoders, feature_cols

def predict_single(model, threshold, input_df):
    proba      = model.predict_proba(input_df)[:, 1][0]
    prediction = 1 if proba >= threshold else 0
    return prediction, proba

def predict_bulk(model, threshold, df):
    probas      = model.predict_proba(df)[:, 1]
    predictions = (probas >= threshold).astype(int)
    return predictions, probas

def preprocess_input(df, feature_cols):
    df = df.reindex(columns=feature_cols, fill_value=0)
    return df   