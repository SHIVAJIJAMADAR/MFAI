import joblib
import numpy as np
from sklearn.linear_model import Ridge

# This is a placeholder. You would collect a dataset of keypoint features
# and ground truth height/weight. Here we generate synthetic data for demo.
# In practice, replace with real data from a dataset like COCO + height/weight labels.

np.random.seed(42)
n_samples = 1000
X = np.random.rand(n_samples, 7) * 0.5  # feature ranges approx
# Synthetic targets with some correlation to features
height = 160 + X[:, 4] * 50 + np.random.randn(n_samples) * 5   # overall height feature
weight = 60 + X[:, 0] * 30 + X[:, 1] * 20 + np.random.randn(n_samples) * 8

height_model = Ridge(alpha=1.0)
weight_model = Ridge(alpha=1.0)
height_model.fit(X, height)
weight_model.fit(X, weight)

import os
os.makedirs('body_regression_models', exist_ok=True)
joblib.dump(height_model, 'body_regression_models/height_model.pkl')
joblib.dump(weight_model, 'body_regression_models/weight_model.pkl')
print("✅ Trained regression models saved.")