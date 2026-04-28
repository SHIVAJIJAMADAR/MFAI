import numpy as np
import joblib
import os

# Synthetic data: HR vs BP from known correlations
np.random.seed(42)
n = 100
hr = np.random.normal(75, 10, n)
systolic = 100 + 0.6 * hr + np.random.normal(0, 5, n)
diastolic = 65 + 0.4 * hr + np.random.normal(0, 4, n)

# Linear regression (normal equation)
X = np.c_[np.ones(n), hr]
beta_sys = np.linalg.inv(X.T @ X) @ X.T @ systolic
beta_dia = np.linalg.inv(X.T @ X) @ X.T @ diastolic

os.makedirs('audio_regression_models', exist_ok=True)
joblib.dump(beta_sys, 'audio_regression_models/systolic_coef.pkl')
joblib.dump(beta_dia, 'audio_regression_models/diastolic_coef.pkl')
print("Audio regression models saved.")