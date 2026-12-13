# CreditGuard AI — Credit Card Fraud Detection

## Run locally
1. Install Python 3.10 or newer.
2. Run: pip install -r requirements.txt
3. Run: streamlit run app.py
4. Upload the original Kaggle creditcard.csv dataset.

## Features
- Random Forest classifier with 20 trees, max_depth=12 and balanced class weights.
- Stratified 80/20 train/test split using random_state=42.
- Duplicate removal for training while preserving original CSV row-number lookup.
- Accuracy, precision, recall, F1, ROC-AUC and PR-AUC evaluation.
- Transaction lookup with predicted class, fraud probability, amount, time, actual label, correctness and split.
- Random Fraud selects a real fraud row from the held-out test set.

Expected columns: Time, V1–V28, Amount, Class. The dataset is uploaded at runtime and is not stored in this repository.
