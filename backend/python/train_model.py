import numpy as np
import pickle
import json
import os
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def train():
    # Simulate multi-modal dataset
    np.random.seed(42)
    n_samples = 500
    image_features = np.random.rand(n_samples, 20)
    audio_features = np.random.rand(n_samples, 15)
    text_features  = np.random.rand(n_samples, 15)
    
    X = np.hstack([image_features, audio_features, text_features])
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=10)
    pca.fit(X_scaled)
    
    # Save model to backend/models/
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(model_dir, exist_ok=True)
    
    with open(os.path.join(model_dir, 'model.pkl'), 'wb') as f:
        pickle.dump({'pca': pca, 'scaler': scaler}, f)
        
    result = {
        "status": "trained",
        "samples": n_samples,
        "input_features": 50,
        "output_components": 10,
        "variance_explained": round(float(sum(pca.explained_variance_ratio_)) * 100, 2)
    }
    print(json.dumps(result))

if __name__ == "__main__":
    train()