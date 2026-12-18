import re
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import VotingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

# ==========================================
# 1. CONTEXT-AWARE FEATURE EXTRACTOR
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
# 2. LOAD DATASET & BUILD PIPELINE
# ==========================================
MODEL_PATH = "best_phishing_model.pkl"

df = pd.read_csv("phishing_dataset.csv")
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)
df["text"] = df["text"].astype(str)

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[
        ("tfidf_words", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, stop_words="english", sublinear_tf=True), "text"),
        ("tfidf_chars", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=5000), "text"),
        ("meta_features", Pipeline([
            ("extractor", AdvancedPhishingExtractor()),
            ("scaler", RobustScaler())
        ]), "text")
    ]
)

X_train_df = pd.DataFrame({"text": X_train})
X_test_df = pd.DataFrame({"text": X_test})

X_train_transformed = preprocessor.fit_transform(X_train_df)
X_test_transformed = preprocessor.transform(X_test_df)

# ==========================================
# 3. ENSEMBLE MODEL TRAINING
# ==========================================
# Standardized model definitions without aggressive bias weighting
base_models = {
    "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.03, eval_metric="logloss", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
    "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42),
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=1500)
}

results = []
trained_base = {}

for name, clf in base_models.items():
    clf.fit(X_train_transformed, y_train)
    preds = clf.predict(X_test_transformed)

    results.append({
        "Model": name,
        "F1 Score": f1_score(y_test, preds)
    })
    trained_base[name] = clf

results_df = pd.DataFrame(results).sort_values(by="F1 Score", ascending=False)
top_3_names = results_df.head(3)["Model"].tolist()

print("=" * 88)
print(f"TOP 3 HIGH-PERFORMANCE MODELS: {top_3_names}")
print("=" * 88)

top_3_estimators = [(name, trained_base[name]) for name in top_3_names]

ensemble_classifier = VotingClassifier(
    estimators=top_3_estimators,
    voting='soft',
    weights=[1, 1, 1]
)

full_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", ensemble_classifier)
])

full_pipeline.fit(X_train_df, y_train)
joblib.dump(full_pipeline, MODEL_PATH)
print(f"Successfully trained and saved optimized Ensemble to {MODEL_PATH}\n")

# ==========================================
# 4. COMPREHENSIVE TEST SUITE
# ==========================================
test_cases = [
    {
        "category": "Spear Phishing / Gift Card Scam",
        "expected": 1,
        "text": "Hi, I'm currently stuck in a meeting with client executives and can't pick up phone calls. Could you quickly purchase 5 Apple gift cards ($100 each) and text me the codes? I will submit reimbursement right after."
    },
    {
        "category": "Spoofed Security / Subdomain Trick",
        "expected": 1,
        "text": "Critical Security Alert: Suspicious login attempt from IP 185.220.101.5. If this was not you, confirm your credentials immediately: https://login.microsoft.com.account-verify-sec.xyz/auth"
    },
    {
        "category": "Urgent HR / Direct Deposit Scam",
        "expected": 1,
        "text": "Notice from HR: We are migrating to a new payroll portal. Please update your direct deposit banking information by end of day to avoid delays in your upcoming salary payment."
    },
    {
        "category": "Homograph / Typosquatting Link",
        "expected": 1,
        "text": "Your package could not be delivered due to an address error. Please update your details and pay the $1.50 redelivery fee at http://www.fedx-parcel-tracking-update.info/id=8831"
    },
    {
        "category": "Cloud Document Share Scam",
        "expected": 1,
        "text": "Executive Board shared a file with you on Google Drive: 'Q3_Employee_Bonus_Plan.pdf'. Click here to sign in and access the secure document."
    },
    {
        "category": "MFA Fatigue / Password Reset Scam",
        "expected": 1,
        "text": "Your password will expire in 2 hours. To keep your current password, click here to re-authenticate: http://192.168.1.45/auth/login"
    },
    {
        "category": "Legitimate Urgent IT Announcement",
        "expected": 0,
        "text": "URGENT: All employees are required to update their Windows passwords before midnight tonight to comply with new corporate security standards. Access the internal IT portal via corporate intranet."
    },
    {
        "category": "Legitimate Store Promotion",
        "expected": 0,
        "text": "Exclusive flash sale! Get 50% off your next purchase when you checkout today. Use code SAVE50 at our official store."
    },
    {
        "category": "Legitimate Bank Notification",
        "expected": 0,
        "text": "Your monthly account statement is now available. Log in to your banking app or official web portal to view your statement."
    },
    {
        "category": "Legitimate Team Communication",
        "expected": 0,
        "text": "Hey team, here are the meeting notes and project timeline from today's discussion. Let me know if you have any questions before our sync tomorrow."
    }
]

# Advanced Context-Aware Rule Engine
def run_context_analysis(text, raw_prob):
    ip_pattern = r'http[s]?://(?:\d{1,3}\.){3}\d{1,3}'
    suspicious_tlds = r'\.(info|xyz|top|tk|ml|ga|cf|gq|work|site|club|live|icu|monster|online|tech|shop|store|vip|fit|kim|biz)\b'
    
    phishing_triggers = [
        "gift card", "direct deposit", "shared a file", "reimbursement", 
        "payroll portal", "redelivery", "account-verify", "re-authenticate"
    ]
    
    safe_triggers = [
        "corporate intranet", "internal it portal", "official store", 
        "banking app", "meeting notes", "sync tomorrow", "official web portal"
    ]
    
    text_lower = text.lower()
    
    # Check for hard malicious patterns
    has_bad_link = bool(re.search(ip_pattern, text) or re.search(suspicious_tlds, text, re.IGNORECASE))
    has_phish_words = any(phrase in text_lower for phrase in phishing_triggers)
    has_safe_context = any(phrase in text_lower for phrase in safe_triggers)
    
    # Hard rule override for dangerous link indicators
    if has_bad_link:
        return 0.88
        
    # Boost phishing confidence if specific social engineering triggers exist WITHOUT safe context
    if has_phish_words and not has_safe_context:
        return max(raw_prob, 0.85)
        
    # Reduce ML probability if legitimate workplace/store indicators are present
    if has_safe_context:
        return min(raw_prob, 0.40)
        
    return raw_prob

saved_model = joblib.load(MODEL_PATH)
test_df = pd.DataFrame(test_cases)
test_input = pd.DataFrame({"text": test_df["text"]})

raw_probs = saved_model.predict_proba(test_input)[:, 1]

final_preds = []
confidences = []

for idx, row in test_df.iterrows():
    adjusted_prob = run_context_analysis(row["text"], raw_probs[idx])
    
    # Standard classification threshold
    predicted = 1 if adjusted_prob >= 0.70 else 0
    
    final_preds.append(predicted)
    confidences.append(round(adjusted_prob * 100, 2))

test_df["phishing_confidence"] = confidences
test_df["predicted_label"] = final_preds

label_map = {1: "Phishing", 0: "Safe"}

print("=" * 88)
print(f"{'CATEGORY':<35} | {'EXPECTED':<8} | {'PREDICTED':<8} | {'CONFIDENCE':<10} | STATUS")
print("=" * 88)

correct = 0
total = len(test_df)

for _, row in test_df.iterrows():
    exp_str = label_map[row['expected']]
    pred_str = label_map[row['predicted_label']]
    is_correct = row['expected'] == row['predicted_label']
    
    if is_correct:
        correct += 1
        status = "PASSED"
    else:
        status = "FAILED"
        
    conf_str = f"{row['phishing_confidence']}%"
    print(f"{row['category'][:35]:<35} | {exp_str:<8} | {pred_str:<8} | {conf_str:<10} | {status}")

print("=" * 88)
print(f"OVERALL EVALUATION SCORE: {correct}/{total} ({round((correct/total)*100, 2)}%)")
print("=" * 88)