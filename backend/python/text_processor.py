import sys
import json
import re
import os

def extract_features(text):
    """
    Extract cholesterol, glucose, smoker, alcohol, active from free text using regex.
    Returns a dictionary with integer values.
    """
    text_lower = text.lower()
    
    # -----------------------------
    # Cholesterol (1=normal, 2=above normal, 3=well above)
    # -----------------------------
    chol_high = re.search(r'cholesterol\s*[:\-\s]*(?:well\s+above|high|elevated|3\b)', text_lower) or \
                re.search(r'high\s+cholesterol', text_lower)
    chol_borderline = re.search(r'cholesterol\s*[:\-\s]*(?:above\s+normal|borderline|2\b)', text_lower)
    chol_normal = re.search(r'cholesterol\s*[:\-\s]*(?:normal|good|1\b)', text_lower) or \
                  re.search(r'normal\s+cholesterol', text_lower)
    
    if chol_high:
        cholesterol = 3
    elif chol_borderline and not chol_high:
        cholesterol = 2
    elif chol_normal:
        cholesterol = 1
    else:
        cholesterol = 1  # default normal
    
    # -----------------------------
    # Glucose (1=normal, 2=above normal, 3=well above)
    # -----------------------------
    gluc_high = re.search(r'glucose\s*[:\-\s]*(?:well\s+above|high|elevated|diabetic|3\b)', text_lower) or \
                re.search(r'high\s+glucose', text_lower)
    gluc_borderline = re.search(r'glucose\s*[:\-\s]*(?:above\s+normal|borderline|prediabetic|2\b)', text_lower) or \
                      re.search(r'borderline\s+high', text_lower)
    gluc_normal = re.search(r'glucose\s*[:\-\s]*(?:normal|good|1\b)', text_lower) or \
                  re.search(r'normal\s+glucose', text_lower)
    
    if gluc_high:
        glucose = 3
    elif gluc_borderline and not gluc_high:
        glucose = 2
    elif gluc_normal:
        glucose = 1
    else:
        glucose = 1  # default normal
    
    # -----------------------------
    # Smoker (0=no, 1=yes)
    # -----------------------------
    smoker_positive = re.search(r'\b(smoke|smoker|smoking|cigarette)\b', text_lower)
    smoker_negative = re.search(r'non[-\s]?smoker|never\s+smoked|does\s+not\s+smoke|not\s+a\s+smoker', text_lower)
    smoker = 1 if (smoker_positive and not smoker_negative) else 0
    
    # -----------------------------
    # Alcohol (0=no, 1=yes)
    # -----------------------------
    alcohol_positive = re.search(r'\b(alcohol|drink|drinks|drinking|wine|beer|liquor|consume)\b', text_lower)
    alcohol_negative = re.search(r'no\s+alcohol|does\s+not\s+(drink|consume)\s+alcohol|not\s+a\s+drinker|non[-\s]?drinker|abstains\s+from\s+alcohol', text_lower)
    alcohol = 1 if (alcohol_positive and not alcohol_negative) else 0
    
    # -----------------------------
    # Active (0=no, 1=yes)
    # -----------------------------
    active_positive = re.search(r'\b(active|exercise|exercises|walk|walks|gym|sport|physical\s+activity)\b', text_lower)
    active_negative = re.search(r'not\s+active|sedentary|inactive|no\s+exercise', text_lower)
    active = 1 if (active_positive and not active_negative) else 0
    
    return {
        "cholesterol": cholesterol,
        "glucose": glucose,
        "smoker": smoker,
        "alcohol": alcohol,
        "active": active
    }

def main(input_path):
    # Read input (file path or raw text)
    if os.path.exists(input_path):
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        text = input_path
    
    features = extract_features(text)
    # Output only JSON to stdout
    print(json.dumps(features))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No input provided"}))
        sys.exit(1)
    main(sys.argv[1])