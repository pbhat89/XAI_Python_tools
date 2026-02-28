"""
experiment_01_shap.py
---------------------
Package  : SHAP (SHapley Additive exPlanations)
Approach : Game theory / Shapley values

What this explores
------------------
SHAP is the most widely used XAI package. It assigns each feature a
"contribution score" to a specific prediction using Shapley values from
cooperative game theory.

Visualisations generated:
  1. Summary plot  — global feature importance + direction across all samples
  2. Waterfall plot — single prediction breakdown (observation 0 from test set)
  3. Bar plot       — mean absolute SHAP values (global ranking)
  4. Dependence plot — how one feature interacts with another
  5. Force plot      — interactive local explanation (saved as HTML)

Run
---
    python experiments/experiment_01_shap.py

Outputs saved to:  wiki/graphs/shap/
"""

import os
import matplotlib
matplotlib.use("Agg")  # non-interactive backend so plots save without a display
import matplotlib.pyplot as plt
import shap

import sys
sys.path.insert(0, os.path.dirname(__file__))
from shared_setup import X_train, X_test, y_train, y_test, model, feature_names

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "wiki", "graphs", "shap")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Compute SHAP values ────────────────────────────────────────────────────
# TreeExplainer is fast and exact for tree-based models (XGBoost, LightGBM, etc.)
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

print(f"SHAP values computed. Shape: {shap_values.shape}")
print(f"  (rows = test samples, cols = features)")

# ── 2. Summary plot — global importance with direction ────────────────────────
# Red = high feature value INCREASES prediction (towards benign)
# Blue = high feature value DECREASES prediction
plt.figure()
shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "01_summary_plot.png"), dpi=120, bbox_inches="tight")
plt.close()
print("Saved: 01_summary_plot.png")

# ── 3. Bar plot — mean absolute SHAP values ───────────────────────────────────
plt.figure()
shap.summary_plot(shap_values, X_test, feature_names=feature_names,
                  plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "02_bar_plot.png"), dpi=120, bbox_inches="tight")
plt.close()
print("Saved: 02_bar_plot.png")

# ── 4. Waterfall plot — single prediction (observation index 0) ───────────────
# Shows exactly how each feature pushed the prediction from the base value
explanation = shap.Explanation(
    values        = shap_values[0],
    base_values   = explainer.expected_value,
    data          = X_test.iloc[0].values,
    feature_names = feature_names,
)
plt.figure()
shap.waterfall_plot(explanation, show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "03_waterfall_plot.png"), dpi=120, bbox_inches="tight")
plt.close()
print("Saved: 03_waterfall_plot.png")

# ── 5. Dependence plot — worst radius vs worst concave points ────────────────
# Reveals how one feature's SHAP value changes across its range,
# coloured by a second feature (auto-selected for strongest interaction).
plt.figure()
shap.dependence_plot("worst radius", shap_values, X_test,
                     feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "04_dependence_plot.png"), dpi=120, bbox_inches="tight")
plt.close()
print("Saved: 04_dependence_plot.png")

# ── 6. Force plot — local explanation as interactive HTML ────────────────────
# The HTML file can be opened in a browser for an interactive view.
force_html = shap.force_plot(
    explainer.expected_value,
    shap_values[0],
    X_test.iloc[0],
    feature_names=feature_names,
    matplotlib=False,
)
shap.save_html(os.path.join(OUT_DIR, "05_force_plot.html"), force_html)
print("Saved: 05_force_plot.html  (open in browser for interactive view)")

print("""
Key observations:
  - worst radius, worst concave points, mean concave points are typically
    the top 3 features in this dataset
  - SHAP is model-agnostic (also works with sklearn, LightGBM, neural nets)
  - TreeExplainer is exact + fast for tree models; KernelExplainer is slower
    but works with any black-box model
""")
