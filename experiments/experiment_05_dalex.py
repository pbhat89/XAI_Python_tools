"""
experiment_05_dalex.py
-----------------------
Package  : DALEX (DrWhy.AI ecosystem)
Approach : Model-agnostic wrappers + Breakdown / SHAP / PDP / LIME / Fairness

What this explores
------------------
Dalex wraps any model into an "Explainer" object and then provides a
collection of local and global explainers. Unique to Dalex are:
  - Breakdown plots    (iBreakDown — different from standard SHAP waterfall)
  - SHAP waterfall via the Dalex wrapper
  - PDP / ALE plots    (global partial dependence)
  - Ceteris Paribus    (what if ONE feature changes, all else equal)
  - Arena dashboard    (drag-and-drop interactive comparison)
  - Fairness module    (compare explanations across subgroups)

All plots are Plotly-based and interactive.

Run
---
    python experiments/experiment_05_dalex.py

Outputs saved to:  wiki/graphs/dalex/
"""

import os
import matplotlib
matplotlib.use("Agg")
import dalex as dx
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(__file__))
from shared_setup import X_train, X_test, y_train, y_test, model, feature_names, target_names

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "wiki", "graphs", "dalex")
os.makedirs(OUT_DIR, exist_ok=True)

# ── 1. Create Dalex Explainer ─────────────────────────────────────────────────
# The Explainer wraps model + data; predict_function bridges any model API.
exp = dx.Explainer(
    model         = model,
    data          = X_test,
    y             = y_test.values,
    label         = "XGBoost Breast Cancer",
    predict_function = lambda m, d: m.predict_proba(d)[:, 1],
)

print(f"Dalex Explainer created: {exp.label}")

# ── 2. Global: Permutation-based variable importance ─────────────────────────
vi = exp.model_parts()
fig_vi = vi.plot(show=False)
fig_vi.write_image(os.path.join(OUT_DIR, "01_variable_importance.png"),
                    width=900, height=600)
print("Saved: 01_variable_importance.png")

# ── 3. Global: PDP plots for top 2 features ───────────────────────────────────
# PDP shows the average marginal effect of a feature on predictions
pdp = exp.model_profile(type="partial", variables=feature_names[:4])
fig_pdp = pdp.plot(show=False)
fig_pdp.write_image(os.path.join(OUT_DIR, "02_pdp_plots.png"),
                     width=900, height=600)
print("Saved: 02_pdp_plots.png")

# ── 4. Local: Breakdown plot for observation 0 ───────────────────────────────
# iBreakDown is unique to Dalex — it attributes contribution differently from SHAP
# by considering feature ordering and interactions.
obs = X_test.iloc[[0]]
breakdown = exp.predict_parts(obs, type="break_down")
fig_bd = breakdown.plot(show=False)
fig_bd.write_image(os.path.join(OUT_DIR, "03_breakdown_plot.png"),
                   width=900, height=500)
print("Saved: 03_breakdown_plot.png")

# ── 5. Local: SHAP values via Dalex wrapper ───────────────────────────────────
shap_local = exp.predict_parts(obs, type="shap")
fig_shap = shap_local.plot(show=False)
fig_shap.write_image(os.path.join(OUT_DIR, "04_shap_waterfall.png"),
                     width=900, height=500)
print("Saved: 04_shap_waterfall.png")

# ── 6. Ceteris Paribus — what-if for one observation ─────────────────────────
# Shows predicted probability as each feature varies, all else held equal.
cp = exp.predict_profile(obs, variables=feature_names[:6])
fig_cp = cp.plot(show=False)
fig_cp.write_image(os.path.join(OUT_DIR, "05_ceteris_paribus.png"),
                   width=900, height=600)
print("Saved: 05_ceteris_paribus.png")

# ── 7. Arena dashboard (optional) ────────────────────────────────────────────
# Dalex Arena is a drag-and-drop comparative dashboard.
# Uncomment to launch:
#
# arena = dx.Arena()
# arena.push_explainer(exp)
# arena.run_server(port=8080)

print("""
Key observations (from the article):
  - Dalex covers more methodology than most: breakdown, SHAP, PDP, ALE, CP
  - iBreakDown (breakdown) is a Dalex-specific local explanation method
  - All plots are interactive Plotly figures — easy to save or embed
  - Arena dashboard allows side-by-side comparison of multiple models
  - One of the few packages with a built-in Fairness module
  - Available in both Python and R (same methodology, different syntax)
""")
