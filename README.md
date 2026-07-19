# 💳 Credit Card Fraud Detection using Random Forest

## Overview

This project aims to detect fraudulent credit card transactions using Machine Learning.

The final model selected is Random Forest because it achieved the best performance among several baseline and ensemble learning models.

Models compared:

- Logistic Regression
- Random Forest
- Gradient Boosting
- AdaBoost
- XGBoost
- LightGBM

---

## Dataset

Dataset characteristics:

- Total transactions: 31,242
- Features: 29 PCA features
- Target:

  - 0 → Non Fraud
  - 1 → Fraud

The dataset is highly imbalanced:

- Non Fraud: 99.67%
- Fraud: 0.33%

SMOTE was used to address class imbalance.

---

## Model Performance

| Metric | Score |
|----------|----------|
| Accuracy | 0.9995 |
| Precision | 1.0000 |
| Recall | 0.8571 |
| F1-Score | 0.9231 |
| ROC-AUC | 0.9983 |

---

## Project Structure

```text
credit-card-fraud-detection/
│
├── app.py
├── requirements.txt
├── README.md
├── model/
├── assets/
├── data/
└── notebooks/
```

## Installation

Clone repository:

```bash
git clone https://github.com/yourusername/credit-card-fraud-detection.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

---

## Features

✅ Dashboard

✅ Manual Prediction

✅ Batch Prediction

✅ Fraud Probability Visualization

✅ Feature Importance

✅ Download Prediction Result

---

## Author

Syahid Nur Khomsyi

Bachelor of Data Science

Telkom University Purwokerto