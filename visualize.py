import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve
import shap
import pickle
import os

# Define paths
data_path = "data/processed_ad_tech.csv"
model_path = "results/models/"
plot_path = "results/plots/"
os.makedirs(plot_path, exist_ok=True)

# Load data and models
df = pd.read_csv(data_path)
X = df.drop('click', axis=1)
y = df['click']

# Load SHAP values and ensure they match the feature matrix
try:
    shap_values = np.load(f"{model_path}/shap_values.npy")
    if len(shap_values) != len(X):
        print(f"Warning: SHAP values ({len(shap_values)} rows) don't match features ({len(X)} rows)")
        # Use a subset that matches
        min_rows = min(len(shap_values), len(X))
        shap_values = shap_values[:min_rows]
        X = X.iloc[:min_rows]
except Exception as e:
    print(f"Error loading SHAP values: {e}")
    exit(1)

# SHAP summary plot
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X, show=False)
plt.savefig(f"{plot_path}/shap_summary.png")
plt.close()

# ROC curves for A/B testing
# Use the same subset of data as used for SHAP values
y = y.iloc[:len(X)]  # Align target with the truncated feature set
rf_pred = pickle.load(open(f"{model_path}/rf_model.pkl", 'rb')).predict_proba(X)[:, 1]
xgb_pred = pickle.load(open(f"{model_path}/xgb_model.pkl", 'rb')).predict_proba(X)[:, 1]
rf_fpr, rf_tpr, _ = roc_curve(y, rf_pred)
xgb_fpr, xgb_tpr, _ = roc_curve(y, xgb_pred)

plt.figure(figsize=(8, 6))
plt.plot(rf_fpr, rf_tpr, label='Random Forest')
plt.plot(xgb_fpr, xgb_tpr, label='XGBoost')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - A/B Testing')
plt.legend()
plt.savefig(f"{plot_path}/roc_curve.png")
plt.close()

print(f"Plots saved to {plot_path}")