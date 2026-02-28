"""
experiment_03_shapash.py
------------------------
Package  : Shapash
Approach : Interactive dashboard wrapping SHAP / LIME contributions

What this explores
------------------
Shapash (by MAIF, a French insurer) compiles SHAP contributions into an
interactive Plotly-based web app. It is designed to be shared with business
users — contributions are shown using human-readable feature labels and
formatted outputs.

Outputs:
  1. Feature importance plot (static PNG)
  2. Local explanation for a single observation (PNG)
  3. SmartExplainer summary to console
  4. Interactive web app launch (optional — commented out by default)

Run
---
    python experiments/experiment_03_shapash.py
    # Uncomment app.run() at the bottom to launch the interactive dashboard.

Outputs saved to:  wiki/graphs/shapash/
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from shapash import SmartExplainer

import sys
sys.path.insert(0, os.path.dirname(__file__))
from shared_setup import X_train, X_test, y_train, y_test, model, feature_names, target_names

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "wiki", "graphs", "shapash")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Create SmartExplainer ──────────────────────────────────────────────────
# Shapash wraps the model + data into a SmartExplainer object which
# auto-computes SHAP contributions under the hood.
xpl = SmartExplainer(
    model      = model,
    features_dict = {feat: feat.replace(" ", "_") for feat in feature_names},
)

# compile() runs SHAP TreeExplainer and prepares all visualisation data
xpl.compile(
    x          = X_test,
    y_target   = y_test.rename("target"),
)

print("SmartExplainer compiled successfully.")
print(f"  Contributions shape: {xpl.contributions.shape}")

# ── 2. Feature importance bar chart ──────────────────────────────────────────
fig_importance = xpl.plot.features_importance()
fig_importance.write_image(
    os.path.join(OUT_DIR, "01_feature_importance.png"), width=900, height=600
)
print("Saved: 01_feature_importance.png")

# ── 3. Local explanation for a single observation ─────────────────────────────
# Shows how each feature pushed this specific prediction up or down.
fig_local = xpl.plot.local_plot(index=X_test.index[0])
fig_local.write_image(
    os.path.join(OUT_DIR, "02_local_explanation.png"), width=900, height=500
)
print("Saved: 02_local_explanation.png")

# ── 4. Contribution plot — all test samples for top feature ──────────────────
top_feature = xpl.features_imp.index[0]  # highest global importance
fig_contrib = xpl.plot.contribution_plot(col=top_feature)
fig_contrib.write_image(
    os.path.join(OUT_DIR, "03_contribution_plot.png"), width=900, height=500
)
print(f"Saved: 03_contribution_plot.png  (feature: {top_feature})")

# ── 5. Print summary info ─────────────────────────────────────────────────────
print("\nTop 5 features by mean absolute contribution:")
print(xpl.features_imp.head(10).to_string())

# ── 6. Launch interactive app (optional) ─────────────────────────────────────
# Uncomment the lines below to launch a local web app on port 8050.
# The app provides an interactive dashboard — great for sharing with stakeholders.
#
# app = xpl.run_app(title_story="Breast Cancer XAI")
# app.run_server(port=8050)

print("""
Key observations:
  - Shapash makes SHAP outputs accessible to non-technical stakeholders
  - The web app (run_app) requires no frontend knowledge to use
  - Works for binary classification, multiclass, and regression
  - Compatible with XGBoost, LightGBM, CatBoost, sklearn models
  - The report feature (xpl.to_pandas()) can export results to CSV
""")
