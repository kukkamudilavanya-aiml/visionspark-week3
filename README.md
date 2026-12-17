# visionspark-week3
# Week 03 – Supervised Machine Learning

## Overview
This repository contains implementations of core supervised machine learning algorithms for both regression and classification tasks using `scikit-learn`.

## Models Implemented
1. **Regression:** Linear Regression & Polynomial Regression (Degree 2)
2. **Classification:** Logistic Regression, k-Nearest Neighbors (kNN), and Support Vector Machine (SVM)

## How to Run
Install the required dependencies and run the script:
```bash
pip install numpy pandas scikit-learn
python week3_supervised_ml.py
```

## Key Observations
- Splitting data into train and test sets before fitting `StandardScaler` prevents data leakage.
- Feature scaling is essential for distance-based models like kNN and margin-based models like SVM.
