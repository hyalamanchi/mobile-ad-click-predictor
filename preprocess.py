import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

# Define paths
data_path = r"C:\Users\hemalatha\Downloads\MobileAD\AD-Tech.csv"
output_path = "data/processed_ad_tech.csv"

# Create output directory if it doesn't exist
os.makedirs("data", exist_ok=True)

# Load dataset
df = pd.read_csv(data_path)

# Handle missing values
df.fillna({'total_impressions': 0, 'viewable_impressions': 0, 'measurable_impressions': 0, 'total_revenue': 0}, inplace=True)

# Derive click target (1 if viewable_impressions > 0, else 0)
df['click'] = (df['viewable_impressions'] > 0).astype(int)

# Select relevant features
features = ['site_id', 'ad_type_id', 'geo_id', 'device_category_id', 'os_id', 'total_impressions']
X = df[features]
y = df['click']

# Encode categorical variables
categorical_cols = ['site_id', 'ad_type_id', 'geo_id', 'device_category_id', 'os_id']
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))

# Scale numerical features
scaler = StandardScaler()
X['total_impressions'] = scaler.fit_transform(X[['total_impressions']])

# Combine features and target
processed_df = pd.concat([X, y], axis=1)

# Save processed data
processed_df.to_csv(output_path, index=False)
print(f"Processed data saved to {output_path}")