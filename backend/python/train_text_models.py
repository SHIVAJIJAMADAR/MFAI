import numpy as np
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

# Synthetic clinical notes for demonstration
texts = [
    "cholesterol normal glucose normal non smoker no alcohol active lifestyle",
    "high cholesterol borderline glucose smoker drinks occasionally sedentary",
    "well above normal cholesterol high glucose non smoker no alcohol active",
    "normal cholesterol normal glucose smoker alcohol consumer inactive",
    # ... add more examples (at least 50 for reasonable performance)
]
# Corresponding labels (make sure they match the texts)
y_chol = [1, 3, 3, 1, ...]   # 1,2,3
y_gluc = [1, 2, 3, 1, ...]
y_smoke = [0, 1, 0, 1, ...]
y_alco = [0, 1, 0, 1, ...]
y_active = [1, 0, 1, 0, ...]

vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
X = vectorizer.fit_transform(texts)

# PCA for dimensionality reduction (LSA)
pca = PCA(n_components=50)
X_pca = pca.fit_transform(X.toarray())

# Train classifiers
clf_chol = LogisticRegression(max_iter=1000).fit(X_pca, y_chol)
clf_gluc = LogisticRegression(max_iter=1000).fit(X_pca, y_gluc)
clf_smoke = LogisticRegression().fit(X_pca, y_smoke)
clf_alco = LogisticRegression().fit(X_pca, y_alco)
clf_active = LogisticRegression().fit(X_pca, y_active)

os.makedirs('text_models', exist_ok=True)
joblib.dump(vectorizer, 'text_models/vectorizer.pkl')
joblib.dump(pca, 'text_models/pca.pkl')
joblib.dump(clf_chol, 'text_models/chol_model.pkl')
joblib.dump(clf_gluc, 'text_models/gluc_model.pkl')
joblib.dump(clf_smoke, 'text_models/smoke_model.pkl')
joblib.dump(clf_alco, 'text_models/alco_model.pkl')
joblib.dump(clf_active, 'text_models/active_model.pkl')
print("Text models trained and saved.")