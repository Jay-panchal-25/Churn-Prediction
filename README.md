# Churn-Prediction

 churn prediction project using an XGBoost model and a Streamlit web app. It trains on the IBM Telco Customer Churn dataset and provides single-customer and bulk CSV predictions, plus a model performance dashboard.

**Highlights**
- End-to-end pipeline: data prep, training, evaluation, and deployment
- Streamlit UI with three pages: single prediction, bulk prediction, model performance
- Saved artifacts: model, optimal threshold, encoders, and feature list

**Tech Stack**
- Python
- pandas, numpy
- scikit-learn
- XGBoost
- Streamlit
- joblib
- matplotlib, seaborn

**Dataset**
- IBM Telco Customer Churn dataset (Excel file expected at `Datasets/Telco_customer_churn.xlsx`)
- Training script drops leakage/ID columns and encodes categorical features via `LabelEncoder`

**Model**
- Algorithm: `XGBClassifier`
- Hyperparameter tuning: `GridSearchCV` (ROC-AUC scoring, 5-fold CV)
- Class imbalance handling: `scale_pos_weight = sqrt(neg/pos)`
- Threshold tuning: chooses the best F1 threshold using the precision-recall curve


**App Pages**
- Single Prediction: input a single customer's details and get churn probability + decision
- Bulk Prediction: upload CSV and download predictions
- Model Performance: metrics, classification report, feature importance, and best params

**Project Structure**
- `app.py` Streamlit landing page
- `pages/1_Single_Prediction.py` Single customer prediction UI
- `pages/2_Bulk_Prediction.py` Bulk CSV prediction UI
- `pages/3_Model_Performance.py` Model metrics, report, and feature importance
- `churn_predication.py` Training script (data prep, model search, evaluation, save artifacts)
- `utils.py` Shared helpers for loading model and running predictions
- `model/` Saved artifacts:
  - `churn_model.pkl`
  - `best_threshold.pkl`
  - `encoders.pkl`
  - `feature_columns.pkl`
- `Datasets/` Training dataset location

**Setup**
1. Create and activate a virtual environment
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Ensure the dataset exists at:
   - `Datasets/Telco_customer_churn.xlsx`

**Train the Model**
Run the training script to generate model artifacts:
```bash
python churn_predication.py
```
This will save files to `model/` and print evaluation metrics to the console.

**Run the App**
```bash
streamlit run app.py
```

**Bulk Prediction CSV Requirements**
- CSV should contain the same feature columns as the training data
- The app will automatically drop leakage columns if they exist:
  - `CustomerID`, `Churn Label`, `Churn Score`, `CLTV`, `Churn Reason`,
    `Count`, `Country`, `State`, `City`, `Zip Code`,
    `Lat Long`, `Latitude`, `Longitude`, `Churn Value`
- `Total Charges` is converted to numeric; rows with invalid values are dropped

