import os
import sys
import json
import warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['GLOG_minloglevel'] = '3'
os.environ['MEDIAPIPE_DISABLE_LOG'] = '1'
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ------------------------------
# 1. Load Trained Regression Coefficients
# ------------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'body_regression_models')
HEIGHT_COEF_PATH = os.path.join(MODEL_DIR, 'height_coef.pkl')
WEIGHT_COEF_PATH = os.path.join(MODEL_DIR, 'weight_coef.pkl')

if os.path.exists(HEIGHT_COEF_PATH) and os.path.exists(WEIGHT_COEF_PATH):
    beta_height = joblib.load(HEIGHT_COEF_PATH)
    beta_weight = joblib.load(WEIGHT_COEF_PATH)
    USE_ML = True
else:
    USE_ML = False
    print(json.dumps({"error": "Regression models not found. Run train_regression.py first."}))
    sys.exit(1)

# ------------------------------
# 2. MediaPipe Setup
# ------------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'mediapipe', 'pose_landmarker_lite.task')
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.PoseLandmarkerOptions(base_options=base_options, running_mode=vision.RunningMode.IMAGE)
detector = vision.PoseLandmarker.create_from_options(options)

# ------------------------------
# 3. Feature Extraction
# ------------------------------
def extract_features(landmarks, image_height):
    LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
    LEFT_HIP, RIGHT_HIP = 23, 24
    LEFT_ANKLE, RIGHT_ANKLE = 27, 28

    ls, rs = landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]
    lh, rh = landmarks[LEFT_HIP], landmarks[RIGHT_HIP]
    la, ra = landmarks[LEFT_ANKLE], landmarks[RIGHT_ANKLE]

    shoulder_width = abs(ls.x - rs.x) * image_height
    hip_width = abs(lh.x - rh.x) * image_height
    shoulder_hip_ratio = hip_width / (shoulder_width + 1e-6)

    shoulder_y = (ls.y + rs.y) / 2 * image_height
    hip_y = (lh.y + rh.y) / 2 * image_height
    ankle_y = (la.y + ra.y) / 2 * image_height
    torso_length = abs(hip_y - shoulder_y)
    leg_length = abs(ankle_y - hip_y)
    torso_leg_ratio = torso_length / (leg_length + 1e-6)

    body_pixel_height = abs(ankle_y - shoulder_y)
    body_norm = body_pixel_height / image_height

    return np.array([1.0, shoulder_hip_ratio, torso_leg_ratio, body_norm])

# ------------------------------
# 4. Main
# ------------------------------
def main(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(json.dumps({"error": f"Could not load image: {image_path}"}))
        return

    image_height, _, _ = image.shape
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    detection_result = detector.detect(mp_image)

    if not detection_result.pose_landmarks:
        print(json.dumps({"error": "Could not detect body pose."}))
        return

    landmarks = detection_result.pose_landmarks[0]
    features = extract_features(landmarks, image_height)

    # Predict using linear model: height = beta_height · features
    height = float(np.dot(beta_height, features))
    weight = float(np.dot(beta_weight, features))

    height = round(max(140, min(210, height)), 1)
    weight = round(max(40, min(150, weight)), 1)

    # Calibration factors (adjust these to your actual measurements)
    HEIGHT_CALIB = 0.898   # 176 / 196
    WEIGHT_CALIB = 0.905   # 74 / 84.5

    height = round(height * HEIGHT_CALIB, 1)
    weight = round(weight * WEIGHT_CALIB, 1)

    print(json.dumps({"height": height, "weight": weight}))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No image path provided."}))
        sys.exit(1)
    main(sys.argv[1])