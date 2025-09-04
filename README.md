# Mobile Ad Click Prediction

This project implements machine learning models to predict ad clicks in mobile advertising using impression data. It uses both Random Forest and XGBoost algorithms to create an effective click prediction system.

## Project Structure

```
MobileAD/
├── AD-Tech.csv              # Original dataset
├── preprocess.py            # Data preprocessing script
├── train_model.py           # Model training script
├── visualize.py             # Visualization script
├── requirements.txt         # Python dependencies
├── data/
│   └── processed_ad_tech.csv # Processed dataset
└── results/
    ├── models/
    │   ├── rf_model.pkl     # Random Forest model
    │   ├── xgb_model.pkl    # XGBoost model
    │   └── shap_values.npy  # SHAP values for model interpretation
    └── plots/
        ├── roc_curve.png    # ROC curves comparison
        └── shap_summary.png # Feature importance visualization
```

## Features

- Data preprocessing and feature engineering
- Model training using Random Forest and XGBoost
- Model evaluation using ROC-AUC metrics
- Feature importance analysis using SHAP values
- Visualization of model performance and insights

## Results

The project achieved impressive results in predicting ad clicks:
- Random Forest Model: AUC = 0.913
- XGBoost Model: AUC = 0.919

## Requirements

```
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
xgboost==2.0.0
shap==0.42.1
matplotlib==3.7.2
seaborn==0.12.2
```

## Setup and Usage

1. Create a virtual environment:
```bash
python -m venv venv
```

2. Activate the virtual environment:
- Windows:
```bash
.\venv\Scripts\activate
```
- Unix/MacOS:
```bash
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the scripts in order:
```bash
python preprocess.py    # Preprocess the data
python train_model.py   # Train the models
python visualize.py     # Generate visualizations
```

## Output

The project generates:
1. Processed dataset in `data/processed_ad_tech.csv`
2. Trained models in `results/models/`
3. Visualization plots in `results/plots/`:
   - ROC curves comparing model performance
   - SHAP summary plot showing feature importance

## Model Insights

- Both models show strong predictive performance with AUC > 0.9
- XGBoost slightly outperforms Random Forest
- Feature importance analysis through SHAP values helps understand key factors in ad click prediction

## Future Improvements

- Implement cross-validation for more robust model evaluation
- Add more advanced feature engineering
- Experiment with hyperparameter tuning
- Add real-time prediction capabilities

## Contributing

Feel free to fork this repository and submit pull requests. For major changes, please open an issue first to discuss what you would like to change.

