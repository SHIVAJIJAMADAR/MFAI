import sys
import json
import pickle
import os
import numpy as np

def predict(data):
    image = data.get('imageData')
    audio = data.get('audioData')
    text  = data.get('textData')

    available = []
    for name, val in [('Image', image), ('Audio', audio), ('Text', text)]:
        if val and len(val) > 0:
            available.append(name)

    weight = 1.0 / len(available) if available else 1.0
    parts  = []

    def pad(arr, size):
        if arr is None: arr = []
        arr = np.array(arr, dtype=float)
        if len(arr) >= size: return arr[:size]
        return np.pad(arr, (0, size - len(arr)))

    # Feature processing
    parts.append(pad(image, 20) * weight if 'Image' in available else np.zeros(20))
    parts.append(pad(audio, 15) * weight if 'Audio' in available else np.zeros(15))
    parts.append(pad(text, 15) * weight if 'Text' in available else np.zeros(15))

    fused = np.concatenate(parts).reshape(1, -1)

    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'model.pkl')
    if not os.path.exists(model_path):
        print(json.dumps({"error": "Model not trained yet."}))
        return

    with open(model_path, 'rb') as f:
        bundle = pickle.load(f)

    scaled  = bundle['scaler'].transform(fused)
    reduced = bundle['pca'].transform(scaled)[0]

    print(json.dumps({
        "reducedFeatures": [round(float(v), 6) for v in reduced],
        "availableModalities": available,
        "adaptiveWeight": round(weight, 4)
    }))

if __name__ == "__main__":
    try:
        # Read data from Node.js argument
        input_data = json.loads(sys.argv[1])
        predict(input_data)
    except Exception as e:
        print(json.dumps({"error": str(e)}))