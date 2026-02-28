"""
experiment_04_explainerdashboard.py
------------------------------------
Package  : ExplainerDashboard (by Oege Dijk)
Approach : Comprehensive Dash-based interactive dashboard

What this explores
------------------
ExplainerDashboard is the most feature-rich dashboard option covered in the
article. It auto-generates a full Dash app covering:
  - Feature importance (permutation + SHAP)
  - SHAP summary + dependence plots
  - Individual prediction breakdowns
  - What-if analysis
  - Model performance metrics
  - Decision tree visualisation

The article notes you can create the full pre-built dashboard with ONE line.
We also demonstrate individual explainer components (inline mode) which
give you more control.

Run
---
    # Full dashboard (opens browser at http://127.0.0.1:8050)
    python experiments/experiment_04_explainerdashboard.py --dashboard

    # Just the explainer object (no server) for offline inspection:
    python experiments/experiment_04_explainerdashboard.py

Prerequisites
-------------
    pip install explainerdashboard
"""

import os
import sys
import argparse

import sys
sys.path.insert(0, os.path.dirname(__file__))
from shared_setup import X_train, X_test, y_train, y_test, model, feature_names, target_names

from explainerdashboard import ClassifierExplainer, ExplainerDashboard
from explainerdashboard.custom import *

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "wiki", "graphs", "explainerdashboard")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Build the ClassifierExplainer ─────────────────────────────────────────
# The explainer wraps model + data and pre-computes SHAP values.
# labels maps y values to class names.
explainer = ClassifierExplainer(
    model,
    X_test,
    y_test,
    labels      = target_names,
    X_background = X_train,  # used for SHAP baseline
)

print("ClassifierExplainer built.")
print(f"  SHAP values shape: {explainer.shap_values().shape}")

# ── 2. Inspect key components without launching the server ───────────────────
print("\nTop 10 features by mean absolute SHAP:")
print(explainer.mean_abs_shap_df().head(10).to_string())

print("\nPrediction for first test sample:")
print(f"  True label : {target_names[y_test.iloc[0]]}")
print(f"  Predicted  : {target_names[explainer.pred_probas()[0].argmax()]}")
print(f"  Confidence : {explainer.pred_probas()[0].max():.4f}")

# ── 3. Save explainer to disk (can be reloaded later without re-computing) ────
explainer_path = os.path.join(OUT_DIR, "explainer.joblib")
explainer.dump(explainer_path)
print(f"\nExplainer saved to: {explainer_path}")
print("  Reload with: explainer = ClassifierExplainer.from_file(path)")

# ── 4. Launch full dashboard (pass --dashboard flag) ─────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--dashboard", action="store_true",
                    help="Launch the full interactive Dash dashboard")
args, _ = parser.parse_known_args()

if args.dashboard:
    print("\nLaunching ExplainerDashboard at http://127.0.0.1:8050 ...")
    print("Press Ctrl+C to stop.")
    # One line to launch the complete pre-built dashboard.
    # Toggle tabs with: tabs=[ImportancesTab(), IndividualPredictionsTab()]
    db = ExplainerDashboard(explainer, title="Breast Cancer XAI")
    db.run(port=8050)
else:
    print("""
To launch the interactive dashboard, run:
    python experiments/experiment_04_explainerdashboard.py --dashboard

Dashboard tabs include:
  - Feature Importance   (global SHAP + permutation importance)
  - Individual Predictions (local waterfall + force plots)
  - What-If Analysis     (slider-based feature manipulation)
  - Model Performance    (ROC, confusion matrix, calibration)
  - Decision Trees       (surrogate tree visualisation)

Key observations (from the article):
  - Most feature-rich dashboard out of the 7 packages
  - Can be overwhelming -- use tab-filtering to simplify
  - ClassifierExplainer for classification, RegressionExplainer for regression
  - Explainer can be serialised and reloaded (no need to retrain for each demo)
""")
