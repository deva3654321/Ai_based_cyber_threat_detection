import joblib
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import VotingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

# ==========================================
# 1. LOAD DATASET & PREPROCESS
# ==========================================
MODEL_PATH = "best_ensemble_url_model.pkl"

print("=" * 88)
print("1. LOADING DATASET & PREPARATION")
print("=" * 88)

df = pd.read_csv("malicious_urls.csv")
print("Initial Dataset Shape:", df.shape)

df = df.dropna(how="all").drop_duplicates()

# Find the label column
label_map = {
    "benign": 0, "safe": 0, "good": 0, "0": 0, 0: 0,
    "malicious": 1, "phishing": 1, "malware": 1, "defacement": 1, "bad": 1, "1": 1, 1: 1
}

label_col = None
for col in ["label", "class_label", "type", "target"]:
    if col in df.columns:
        label_col = col
        break

if not label_col:
    raise ValueError(f"Could not find label column. Available columns: {list(df.columns)}")

print(f"Using target label column: '{label_col}'")

if df[label_col].dtype == "object":
    df["label"] = df[label_col].astype(str).str.strip().str.lower().map(label_map)
else:
    df["label"] = df[label_col].map(label_map)

df.dropna(subset=["label"], inplace=True)
df["label"] = df["label"].astype(int)

# Drop non-numeric metadata or label columns to isolate features
drop_cols = ["class_label", "label", "type", "reachability_class", "norm_actions", "tld"]
existing_drops = [c for c in drop_cols if c in df.columns]

X = df.drop(columns=existing_drops, errors="ignore")
y = df["label"]

# Handle boolean and non-numeric fields safely
X = X.replace({True: 1, False: 0})
X = pd.get_dummies(X, drop_first=True, dtype=int)
X = X.replace([np.inf, -np.inf], np.nan)

feature_names = X.columns.tolist()
print(f"Total Numerical Features Extracted: {len(feature_names)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Train Set: {X_train.shape[0]} rows | Test Set: {X_test.shape[0]} rows")

# Preprocessing transformation step for numerical inputs
feature_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler())
])

print("Scaling and preprocessing feature matrix...")
X_train_transformed = feature_pipeline.fit_transform(X_train)
X_test_transformed = feature_pipeline.transform(X_test)

# ==========================================
# 2. ENSEMBLE MODEL TRAINING
# ==========================================
print("\n" + "=" * 88)
print("2. TRAINING & EVALUATING BASE MODELS")
print("=" * 88)

base_models = {
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=-1),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=15, class_weight="balanced", random_state=42, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1),
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")
}

results = []
trained_base = {}

for name, clf in base_models.items():
    clf.fit(X_train_transformed, y_train)
    preds = clf.predict(X_test_transformed)
    
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_test_transformed)[:, 1]
    else:
        probs = preds

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        "F1 Score": round(f1_score(y_test, preds, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_test, probs), 4)
    })
    trained_base[name] = clf

results_df = pd.DataFrame(results).sort_values(by="F1 Score", ascending=False)
print("\nBase Model Performance Ranking:")
print(results_df.to_string(index=False))

# Select Top 3 Models for Soft Voting
top_3_names = results_df.head(3)["Model"].tolist()
print(f"\nTop 3 High-Performance Models Selected: {top_3_names}")

top_3_estimators = [(name, trained_base[name]) for name in top_3_names]

ensemble_classifier = VotingClassifier(
    estimators=top_3_estimators,
    voting="soft",
    n_jobs=-1
)

full_pipeline = Pipeline([
    ("preprocessor", feature_pipeline),
    ("classifier", ensemble_classifier)
])

print("\nFitting End-to-End Ensemble Pipeline...")
full_pipeline.fit(X_train, y_train)

# Evaluate Ensemble
ens_preds = full_pipeline.predict(X_test)
ens_probs = full_pipeline.predict_proba(X_test)[:, 1]

ens_results = {
    "Model": "Top-3 Soft Voting Ensemble",
    "Accuracy": round(accuracy_score(y_test, ens_preds), 4),
    "Precision": round(precision_score(y_test, ens_preds, zero_division=0), 4),
    "Recall": round(recall_score(y_test, ens_preds, zero_division=0), 4),
    "F1 Score": round(f1_score(y_test, ens_preds, zero_division=0), 4),
    "ROC-AUC": round(roc_auc_score(y_test, ens_probs), 4)
}

results.append(ens_results)

# Serialization
artifact = {
    "pipeline": full_pipeline,
    "feature_names": feature_names,
    "label_mapping": {0: "Safe", 1: "Malicious"}
}

joblib.dump(artifact, MODEL_PATH)
joblib.dump(feature_names, "url_feature_names.pkl")
print(f"Successfully saved pipeline artifact to: {MODEL_PATH}")

# ==========================================
# 3. FINAL EVALUATION REPORT
# ==========================================
final_results_df = pd.DataFrame(results).sort_values(by="F1 Score", ascending=False)
print("\n" + "=" * 88)
print("FINAL EVALUATION METRICS SUMMARY")
print("=" * 88)
print(final_results_df.to_string(index=False))
print("=" * 88)