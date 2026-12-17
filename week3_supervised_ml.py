import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import r2_score, accuracy_score

# 1. Regression Models (Linear & Polynomial Regression)
X_reg, y_reg = make_regression(n_samples=200, n_features=1, noise=15, random_state=42)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

lin_reg = LinearRegression()
lin_reg.fit(X_train_r, y_train_r)
print(f"Linear Regression R2: {r2_score(y_test_r, lin_reg.predict(X_test_r)):.4f}")

poly = PolynomialFeatures(degree=2)
poly_reg = LinearRegression()
poly_reg.fit(poly.fit_transform(X_train_r), y_train_r)
print(f"Polynomial Regression R2: {r2_score(y_test_r, poly_reg.predict(poly.transform(X_test_r))):.4f}")

# 2. Classification Models (Logistic Regression, kNN, SVM)
X_clf, y_clf = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "kNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (RBF)": SVC(C=1.0, kernel="rbf", random_state=42),
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(f"{name} Accuracy: {accuracy_score(y_test, model.predict(X_test_scaled)):.4f}")
