"""
shared_setup.py
---------------
Common dataset loading and XGBoost model training used across ALL experiments.

The article uses the sklearn Breast Cancer dataset throughout:
  - Binary classification (malignant vs benign)
  - 30 numeric features derived from cell nucleus images
  - 569 samples total

Import this in every experiment file:
    from shared_setup import X_train, X_test, y_train, y_test, model, feature_names
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb

# ── Load dataset ──────────────────────────────────────────────────────────────
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  # 1 = benign, 0 = malignant

feature_names = list(data.feature_names)
target_names  = list(data.target_names)   # ["malignant", "benign"]

# ── Train / test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train a basic XGBoost classifier ─────────────────────────────────────────
# Kept simple intentionally — XAI packages work well with tree-based models
# and this matches the article's approach.
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    use_label_encoder=False,
)
model.fit(X_train, y_train)

# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == "__main__":
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)
    print(f"XGBoost accuracy on test set: {acc:.4f}")
    print()
    print(classification_report(y_test, preds, target_names=target_names))
    print(f"Training samples : {len(X_train)}")
    print(f"Test samples     : {len(X_test)}")
    print(f"Features         : {len(feature_names)}")
