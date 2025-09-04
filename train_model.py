import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
import xgboost as xgb
import shap
import pickle
import os

# Define paths
data_path = "data/processed_ad_tech.csv"
model_path = "results/models/"
os.makedirs(model_path, exist_ok=True)

# Load processed data
df = pd.read_csv(data_path)
X = df.drop('click', axis=1)
y = df['click']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_pred)

# Train XGBoost
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict_proba(X_test)[:, 1]
xgb_auc = roc_auc_score(y_test, xgb_pred)

# SHAP for model interpretability
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

# Save models and SHAP values
with open(f"{model_path}/rf_model.pkl", 'wb') as f:
    pickle.dump(rf, f)
with open(f"{model_path}/xgb_model.pkl", 'wb') as f:
    pickle.dump(xgb_model, f)
np.save(f"{model_path}/shap_values.npy", shap_values)

print(f"Random Forest AUC: {rf_auc:.3f}")
print(f"XGBoost AUC: {xgb_auc:.3f}")
print(f"Models and SHAP values saved to {model_path}")