import sys
import re
import math
import joblib
import pandas as pd
import numpy as np
from urllib.parse import urlparse

MODEL_PATH = "best_ensemble_url_model.pkl"

# ==========================================
# 1. DYNAMIC URL FEATURE EXTRACTOR
# ==========================================
def extract_url_features(url_string, target_feature_names):
    """
    Extracts structural, lexical, and statistical features from a raw URL string,
    aligning them strictly to the training dataset's expected feature matrix.
    """
    parsed = urlparse(url_string if "://" in url_string else f"http://{url_string}")
    domain = parsed.netloc or parsed.path.split('/')[0]
    path = parsed.path
    query = parsed.query
    
    # Calculate Shannon Entropy of the URL string
    def calculate_entropy(s):
        if not s:
            return 0.0
        prob = [float(s.count(c)) / len(s) for c in set(s)]
        return -sum(p * math.log2(p) for p in prob)

    # Standard lexical dictionary
    extracted = {
        "url_len": len(url_string),
        "url_length": len(url_string),
        "domain_len": len(domain),
        "domain_length": len(domain),
        "path_len": len(path),
        "path_length": len(path),
        "count_dir": path.count('/'),
        "count_embed_domain": 1 if ("http" in path or "https" in path or "www" in path) else 0,
        "is_ip": 1 if re.search(r'^(?:\d{1,3}\.){3}\d{1,3}$', domain.split(':')[0]) else 0,
        "use_of_ip": 1 if re.search(r'^(?:\d{1,3}\.){3}\d{1,3}$', domain.split(':')[0]) else 0,
        "count_dot": url_string.count('.'),
        "count_hyphen": url_string.count('-'),
        "count_at": url_string.count('@'),
        "count_question": url_string.count('?'),
        "count_percent": url_string.count('%'),
        "count_equal": url_string.count('='),
        "count_http": url_string.lower().count('http'),
        "count_https": url_string.lower().count('https'),
        "count_www": url_string.lower().count('www'),
        "count_digits": sum(c.isdigit() for c in url_string),
        "count_letters": sum(c.isalpha() for c in url_string),
        "entropy": calculate_entropy(url_string),
        "hostname_length": len(domain),
        "num_subdomains": max(0, domain.count('.') - 1)
    }

    # Build the exact dataframe matching the trained model's columns
    feature_dict = {}
    for col in target_feature_names:
        col_lower = col.lower()
        if col in extracted:
            feature_dict[col] = extracted[col]
        elif col_lower in extracted:
            feature_dict[col] = extracted[col_lower]
        else:
            # Look for substring dynamic matches for custom dataset features
            match_found = False
            for key, val in extracted.items():
                if key in col_lower or col_lower in key:
                    feature_dict[col] = val
                    match_found = True
                    break
            if not match_found:
                feature_dict[col] = 0

    return pd.DataFrame([feature_dict])[target_feature_names]

# ==========================================
# 2. HYBRID PREDICTION ENGINE
# ==========================================
def analyze_url(raw_input, artifact):
    pipeline = artifact["pipeline"]
    feature_names = artifact["feature_names"]

    # Handle raw numerical string inputs vs raw URLs
    input_df = extract_url_features(raw_input, feature_names)

    # 1. Pipeline Ensemble Model Prediction
    raw_prob = pipeline.predict_proba(input_df)[:, 1][0]

    # 2. Rule-Based Security Heuristics (Contextual Guardrails)
    suspicious_tlds = r'\.(info|xyz|top|tk|ml|ga|cf|gq|work|site|club|live|icu|monster|online|tech|shop|store|vip|fit|kim|biz)\b'
    ip_pattern = r'http[s]?://(?:\d{1,3}\.){3}\d{1,3}'
    
    is_raw_ip = bool(re.search(ip_pattern, raw_input))
    has_suspicious_tld = bool(re.search(suspicious_tlds, raw_input, re.IGNORECASE))
    has_at_symbol = "@" in raw_input
    excessive_subdomains = raw_input.count('.') > 4

    # Apply adjustments for high-risk indicators
    if is_raw_ip or (has_suspicious_tld and has_at_symbol):
        adjusted_prob = max(raw_prob, 0.92)
    elif has_suspicious_tld or excessive_subdomains:
        adjusted_prob = max(raw_prob, 0.82)
    else:
        adjusted_prob = raw_prob

    # Final Classification Thresholding
    label = "MALICIOUS" if adjusted_prob >= 0.50 else "SAFE"
    confidence = round(adjusted_prob * 100, 2) if label == "MALICIOUS" else round((1 - adjusted_prob) * 100, 2)

    return label, confidence

# ==========================================
# 3. INTERACTIVE CLI RUNNER
# ==========================================
if __name__ == "__main__":
    try:
        artifact = joblib.load(MODEL_PATH)
        # Ensure compatibility if loaded object is a raw pipeline instead of dict artifact
        if not isinstance(artifact, dict):
            feature_names = joblib.load("url_feature_names.pkl")
            artifact = {"pipeline": artifact, "feature_names": feature_names}
            
        print(f"[*] Successfully loaded trained ensemble model from '{MODEL_PATH}'\n")
    except Exception as e:
        print(f"[!] Error loading model file: {e}")
        print("Please ensure your training script has been executed and generated 'best_ensemble_url_model.pkl'.")
        sys.exit(1)

    print("=" * 70)
    print("         VIGIL MALICIOUS URL DETECTION ENGINE - LIVE ANALYSIS       ")
    print("=" * 70)

    if len(sys.argv) > 1:
        user_input = " ".join(sys.argv[1:]).strip()
    else:
        user_input = input("\nPaste the URL to inspect:\n> ").strip()

    if not user_input:
        print("\n[!] No input provided. Exiting.")
        sys.exit(0)

    label, confidence = analyze_url(user_input, artifact)

    print("\n" + "=" * 70)
    print("DETECTION RESULT:")
    print("=" * 70)
    print(f"STATUS     : {label}")
    print(f"CONFIDENCE : {confidence}%")
    print("=" * 70)