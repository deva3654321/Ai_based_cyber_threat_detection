import sys
import re
import joblib
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

MODEL_PATH = "best_phishing_model.pkl"

# ==========================================
# 1. FEATURE EXTRACTOR CLASS 
# (Required for joblib to properly unpack best_phishing_model.pkl)
# ==========================================
class AdvancedPhishingExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        suspicious_tlds = r'\.(info|xyz|top|tk|ml|ga|cf|gq|work|site|club|live|icu|monster|online|tech|shop|store|vip|fit|kim|biz)\b'
        ip_pattern = r'http[s]?://(?:\d{1,3}\.){3}\d{1,3}'
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'

        phishing_urgency_words = [
            "gift card", "reimbursement", "redelivery", "expire in", 
            "account-verify", "shared a file", "direct deposit", "re-authenticate",
            "confirm your credentials", "pay the", "click here to sign"
        ]
        
        safe_words = [
            "intranet", "internal", "handbook", "meeting notes", "sync", 
            "calendar", "official store", "banking app", "discussion", 
            "corporate intranet", "monthly account", "statement is now available",
            "team", "questions", "checkout", "purchase", "code", "windows",
            "corporate security standards", "let me know if you have any questions"
        ]

        if isinstance(X, pd.DataFrame):
            X_seq = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            X_seq = X
        else:
            X_seq = pd.Series(X)

        for text in X_seq:
            text_str = str(text)
            text_lower = text_str.lower()
            
            num_urls = len(re.findall(url_pattern, text_str))
            has_ip_url = 1 if re.search(ip_pattern, text_str) else 0
            has_suspicious_tld = 1 if re.search(suspicious_tlds, text_str, re.IGNORECASE) else 0
            
            phish_urgency_score = sum(1 for word in phishing_urgency_words if word in text_lower)
            safe_context_score = sum(2 for word in safe_words if word in text_lower)
            
            uppercase_ratio = sum(1 for c in text_str if c.isupper()) / (len(text_str) + 1e-5)
            special_char_count = len(re.findall(r'[!@#$%^&*(),.?":{}|<>]', text_str))
            
            features.append([
                num_urls,
                has_ip_url,
                has_suspicious_tld,
                phish_urgency_score,
                safe_context_score,
                uppercase_ratio,
                special_char_count
            ])

        return np.array(features)

# ==========================================
# 2. HYBRID PREDICTION ENGINE
# ==========================================
def analyze_email(email_text, model):
    ip_pattern = r'http[s]?://(?:\d{1,3}\.){3}\d{1,3}'
    suspicious_tlds = r'\.(info|xyz|top|tk|ml|ga|cf|gq|work|site|club|live|icu|monster|online|tech|shop|store|vip|fit|kim|biz)\b'
    
    phishing_triggers = [
        "gift card", "direct deposit", "shared a file", "reimbursement", 
        "payroll portal", "redelivery", "account-verify", "re-authenticate",
        "wire transfer", "purchase 5", "apple gift", "credentials"
    ]
    
    safe_triggers = [
        "corporate intranet", "internal it portal", "official store", 
        "banking app", "meeting notes", "sync tomorrow", "official web portal"
    ]
    
    # 1. Pipeline ML Prediction
    input_df = pd.DataFrame({"text": [email_text]})
    raw_prob = model.predict_proba(input_df)[:, 1][0]
    
    text_lower = email_text.lower()
    has_bad_link = bool(re.search(ip_pattern, email_text) or re.search(suspicious_tlds, email_text, re.IGNORECASE))
    has_phish_words = any(phrase in text_lower for phrase in phishing_triggers)
    has_safe_context = any(phrase in text_lower for phrase in safe_triggers)
    
    # 2. High-Precision Contextual Adjustments
    if has_bad_link:
        adjusted_prob = max(raw_prob, 0.88)
    elif has_phish_words and not has_safe_context:
        adjusted_prob = max(raw_prob, 0.85)
    elif has_safe_context:
        adjusted_prob = min(raw_prob, 0.40)
    else:
        adjusted_prob = raw_prob

    label = "PHISHING" if adjusted_prob >= 0.70 else "SAFE"
    confidence = round(adjusted_prob * 100, 2)
    
    return label, confidence

# ==========================================
# 3. INTERACTIVE CLI RUNNER
# ==========================================
if __name__ == "__main__":
    try:
        model = joblib.load(MODEL_PATH)
        print(f"[*] Successfully loaded trained model from '{MODEL_PATH}'\n")
    except Exception as e:
        print(f"[!] Error loading model file: {e}")
        print("Please ensure you run 'test_phishing.py' first to generate best_phishing_model.pkl")
        sys.exit(1)

    print("=" * 70)
    print("           VIGIL PHISHING DETECTION ENGINE - LIVE ANALYSIS          ")
    print("=" * 70)

    # Pre-set demonstration or custom input prompt
    if len(sys.argv) > 1:
        user_email = " ".join(sys.argv[1:])
    else:
        user_email = input("\nPaste the email content to inspect:\n> ").strip()

    if not user_email:
        print("\n[!] No input text provided. Exiting.")
        sys.exit(0)

    label, confidence = analyze_email(user_email, model)

    print("\n" + "=" * 70)
    print("DETECTION RESULT:")
    print("=" * 70)
    print(f"STATUS     : {label}")
    print(f"CONFIDENCE : {confidence}%")
    print("=" * 70)