import numpy as np
import joblib
import os

# ------------------------------
# Generate Synthetic Training Data
# ------------------------------
np.random.seed(42)
n_samples = 200

# Features: [shoulder_hip_ratio, torso_leg_ratio, body_pixel_height_norm]
# These will be derived from real keypoints, but here we simulate plausible ranges
shoulder_hip_ratio = np.random.normal(1.0, 0.1, n_samples)   # mean 1.0
torso_leg_ratio = np.random.normal(0.9, 0.1, n_samples)     # mean 0.9
body_pixel_norm = np.random.normal(0.6, 0.1, n_samples)     # normalized body height in image

X = np.column_stack([shoulder_hip_ratio, torso_leg_ratio, body_pixel_norm])

# Target: height (cm) and weight (kg) with realistic correlations
height = 160 + 20 * torso_leg_ratio + 30 * body_pixel_norm + np.random.normal(0, 5, n_samples)
weight = 50 + 30 * shoulder_hip_ratio + 20 * body_pixel_norm + np.random.normal(0, 8, n_samples)

# Clip to realistic ranges
height = np.clip(height, 140, 200)
weight = np.clip(weight, 40, 130)

# ------------------------------
# Train Linear Regression using Normal Equation
# ------------------------------
# Add bias term
X_b = np.c_[np.ones((n_samples, 1)), X]

# Normal equation: beta = (X^T X)^-1 X^T y
beta_height = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ height
beta_weight = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ weight

print("Height coefficients (bias, sh_ratio, tl_ratio, body_norm):", beta_height)
print("Weight coefficients:", beta_weight)

# ------------------------------
# Save Models
# ------------------------------
os.makedirs('body_regression_models', exist_ok=True)
joblib.dump(beta_height, 'body_regression_models/height_coef.pkl')
joblib.dump(beta_weight, 'body_regression_models/weight_coef.pkl')
print("✅ Regression coefficients saved.")