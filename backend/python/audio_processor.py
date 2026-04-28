import sys
import json
import numpy as np
import scipy.signal as signal
import librosa
import joblib
import os

# ------------------------------
# 1. Heart Rate Detection from Audio
# ------------------------------
def detect_heart_rate(audio_path, sr=1000):
    """
    Detect heart rate (BPM) from a heartbeat audio file.
    Assumes a clean PCG signal with clear S1/S2 sounds.
    """
    y, sr = librosa.load(audio_path, sr=sr)
    
    # Bandpass filter (20-200 Hz for heart sounds)
    sos = signal.butter(4, [20, 200], btype='bandpass', fs=sr, output='sos')
    y_filt = signal.sosfilt(sos, y)
    
    # Envelope extraction using Hilbert transform
    analytic_signal = signal.hilbert(y_filt)
    envelope = np.abs(analytic_signal)
    
    # Find peaks (heartbeats)
    peaks, _ = signal.find_peaks(envelope, distance=sr*0.5, height=np.mean(envelope))
    
    if len(peaks) < 2:
        return None
    
    # Calculate average interval in seconds
    intervals = np.diff(peaks) / sr
    mean_interval = np.mean(intervals)
    heart_rate = 60.0 / mean_interval
    return heart_rate

# ------------------------------
# 2. BP Estimation via Linear Regression
# ------------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'audio_regression_models')
SYSTOLIC_MODEL_PATH = os.path.join(MODEL_DIR, 'systolic_coef.pkl')
DIASTOLIC_MODEL_PATH = os.path.join(MODEL_DIR, 'diastolic_coef.pkl')

def estimate_bp(heart_rate):
    if not os.path.exists(SYSTOLIC_MODEL_PATH):
        # Fallback heuristic: very rough approximation
        systolic = 90 + 0.5 * heart_rate
        diastolic = 60 + 0.3 * heart_rate
        return round(systolic, 1), round(diastolic, 1)
    
    beta_sys = joblib.load(SYSTOLIC_MODEL_PATH)  # [intercept, slope]
    beta_dia = joblib.load(DIASTOLIC_MODEL_PATH)
    systolic = beta_sys[0] + beta_sys[1] * heart_rate
    diastolic = beta_dia[0] + beta_dia[1] * heart_rate
    return round(systolic, 1), round(diastolic, 1)

# ------------------------------
# 3. Main
# ------------------------------
def main(audio_path):
    hr = detect_heart_rate(audio_path)
    if hr is None:
        print(json.dumps({"error": "Could not detect heart rate. Ensure the audio contains clear heartbeat sounds."}))
        return
    
    systolic, diastolic = estimate_bp(hr)
    print(json.dumps({"systolic": systolic, "diastolic": diastolic, "heart_rate": round(hr, 1)}))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No audio path provided."}))
        sys.exit(1)
    main(sys.argv[1])