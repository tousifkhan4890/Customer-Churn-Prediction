# Customer Churn Prediction using Random Forest

## Project Overview
This project predicts customer churn for a telecom company using a Random Forest
classifier, helping identify customers likely to leave so the business can take
retention action.

## Dataset Information
- Source: Telco Customer Churn Dataset (Kaggle) — https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- Rows: 7,043 customers, 21 columns
- Target variable: Churn (Yes/No)
- Features: demographics, account info (tenure, contract type), services subscribed, billing info

## Environment Setup
```bash
pip install -r requirements.txt
```

## Feature Engineering Steps
- Converted `TotalCharges` from text to numeric (11 rows had blank values, filled with median)
- Dropped `customerID` (non-predictive identifier)
- Label-encoded all categorical columns (gender, Contract, PaymentMethod, etc.)
- Encoded target `Churn` as 1/0

## EDA Findings
- The dataset is moderately imbalanced: roughly 26–27% churn vs 73–74% no-churn
- Customers on month-to-month contracts show noticeably higher churn than one/two-year contract customers
- Newer customers (low tenure) churn far more often than long-tenured customers

<!-- IMAGE PLACEHOLDER 1: Insert your Churn Distribution bar chart here -->
![Churn Distribution](screenshots/churn_distribution.png)

## Model Training Process
- Random Forest Classifier (scikit-learn), 100 trees baseline
- Train/test split: 80/20, stratified on target
- Hyperparameter tuning via GridSearchCV over `n_estimators`, `max_depth`, `min_samples_split` (3-fold CV)

## Results and Conclusions
- Baseline test accuracy: **79.2%**
- Classification report (baseline model):

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (No Churn) | 0.83 | 0.90 | 0.86 | 1035 |
| 1 (Churn) | 0.64 | 0.50 | 0.56 | 374 |

- Best hyperparameters found: `max_depth=10, min_samples_split=5, n_estimators=200`
- Best cross-validation score: **80.4%**

### Confusion Matrix
<!-- IMAGE PLACEHOLDER 2: Insert your Confusion Matrix chart here -->
![Confusion Matrix](screenshots/confusion_matrix.png)

The model correctly identified 928 non-churners and 188 churners, but misclassified 186 actual churners as non-churners and 107 non-churners as churners.

### Feature Importance
<!-- IMAGE PLACEHOLDER 3: Insert your Top 10 Feature Importance chart here -->
![Feature Importance](screenshots/feature_importance.png)

Top predictive features: **TotalCharges**, **MonthlyCharges**, **tenure**, and **Contract type** — billing and account-tenure factors dominate the model's decisions, followed by contract type and support-related services.

### Conclusion
- The tuned model reaches roughly 79–80% accuracy, consistent between baseline and tuned versions
- Recall on the churn class is only 0.50, meaning the model misses about half of actual churners — a known effect of the class imbalance (only ~27% of customers churn)
- Future improvement ideas: try `class_weight='balanced'`, SMOTE oversampling, or threshold tuning to improve churn recall

## Screenshots
See `/screenshots` folder for the churn distribution plot, confusion matrix, and feature importance chart.
